"""The GrimeMadsen lipid model: its pair, its parameter sets, and what is built."""

import math

import numpy as np
import pytest

import boonza
from boonza import grimemadsen as gm
from boonza.analysis import Cluster
from boonza.md import warm_up

pytest.importorskip("openmm")

KT = gm.KB * gm.TEMPERATURE


def _two(model, lipid1, bead1, lipid2, bead2, r):
    """Two molecules far apart but for one bead of each, ``r`` Å from the other."""
    far = np.array([[1000.0 * k, 500.0, 0.0] for k in range(4)])
    x1, x2 = far.copy(), far + [0.0, 3000.0, 0.0]
    x1[bead1], x2[bead2] = [0.0, 0.0, 0.0], [r, 0.0, 0.0]
    s = gm.build([(lipid1, x1), (lipid2, x2)], model=model)
    for name in ("stretch_harm", "angle_harm"):
        if name in s.tables:
            s.del_table(name)
    return boonza.openmm_energies(s)["nonbonded"]


def _energy(a, b, r0, rc, r):
    """The pair in closed form, kT: the integral of its force from r to rc."""
    ka, kb = math.pi / 2 / r0, math.pi / (rc - r0)
    if r <= r0:
        return a / ka * (1 - math.sin(ka * r)) - 2 * b / kb
    return b / kb * (math.cos(kb * (rc - r)) - 1) if r <= rc else 0.0


@pytest.mark.parametrize(("model", "lipid", "bead", "kind"), [
    ("wen2025", "PL", 0, "H"), ("wen2025", "PL", 1, "I"), ("wen2025", "PL", 3, "T"),
    ("wen2025", "TG", 0, "TGI"), ("kim2022", "PLS", 0, "H"), ("kim2022", "PLT", 1, "I"),
    ("kim2022", "TG", 0, "TGI"), ("kim2027", "PL", 1, "PLI"), ("kim2027", "TG", 0, "TGI"),
    ("kim2027", "TG", 3, "TGT"),
])  # fmt: skip
def test_pair_is_the_closed_form(model, lipid, bead, kind):
    a, b, r0, rc = gm.MODELS[model].pair(kind, kind)
    for r in (0.5, 0.5 * r0, r0, 0.5 * (r0 + rc), rc - 0.01, rc + 0.5):
        got = _two(model, lipid, bead, lipid, bead, r)
        assert got == pytest.approx(_energy(a, b, r0, rc, r) * KT, abs=1e-6)


def test_what_the_optimized_set_changed():
    """Wen et al.: a head as large as a tail, a smaller interface bead that pulls 10%
    further, and twice the push; the pull itself is the same."""
    wen, kim = gm.MODELS["wen2025"], gm.MODELS["kim2022"]
    assert wen.pair("H", "H") == (30.0, 0.0, 7.5, 15.0)
    assert kim.pair("H", "H") == (25.0, 0.0, 4.5, 15.0)
    assert wen.pair("I", "I") == pytest.approx((50.0, 7 / 3 / 7.5, 6.3, 16.5))
    assert kim.pair("I", "I") == pytest.approx((25.0, 7 / 3 / 7.5, 7.5, 15.0))
    assert wen.pair("T", "T")[1:] == kim.pair("T", "T")[1:]
    assert kim.pair("TGI", "TGI")[1] == pytest.approx(1.1 * kim.pair("T", "T")[1])
    assert wen.pair("TGI", "TGI")[1] == wen.pair("T", "T")[1]  # one pull for all
    for m in (wen, kim):
        assert m.pair("TGI", "T")[1] == m.pair("T", "T")[1]
        for pair in (("H", "I"), ("H", "T"), ("I", "T"), ("I", "TGI"), ("H", "TGI")):
            assert m.pair(*pair)[1] == 0.0  # these only push
    # the triglyceride is kim2022's with itself in both (wen2025 names its tail TGT),
    # but for the pull between glycerols
    for a, b in (("TGI", "T"), ("T", "T")):
        mine = wen.pair(*("TGT" if x == "T" else x for x in (a, b)))
        assert mine == pytest.approx(kim.pair(a, b))
    assert wen.pair("TGI", "TGI") == pytest.approx(kim.pair("T", "T"))
    # and where it meets the optimized phospholipid the push is 35 kT/Å, between
    # the two, with kim2022's pulls and reach
    for tg in ("TGI", "TGT"):
        for pl in ("T", "I", "H"):
            theirs = kim.pair("T" if tg == "TGT" else tg, pl)
            assert wen.pair(tg, pl) == pytest.approx((35.0, *theirs[1:]))
    # the well is where the two pieces meet, -2 b (rc - r0) / pi deep
    assert _two("wen2025", "PL", 1, "PL", 1, 6.3) / KT == pytest.approx(
        -2 * (7 / 3 / 7.5) * (16.5 - 6.3) / math.pi, abs=1e-6)  # fmt: skip


def test_diacylglycerol():
    """DG: a glycerol and two phospholipid tails, bending freely.  Its glycerol is a tail
    to itself (an oil), a tail pulls it less than another tail, and the phospholipid's
    interface bead pulls it."""
    wen = gm.MODELS["wen2025"]
    dg = wen.molecules["DG"]
    assert dg.beads == ("DGI", "T", "T") and dg.names == ("G", "T1", "T2")
    assert dg.angle is None and dg.separation == 1 and dg.mass is None
    assert wen.pair("DGI", "DGI") == wen.pair("T", "T")
    # a tail pulls the glycerol 0.8 times as hard as another tail, and pushes it at 35
    assert wen.pair("DGI", "T") == pytest.approx((35.0, 0.8 * gm.B, 7.5, 15.0))
    # the interface pulls it as it pulls another of itself, but over 15 Å
    assert wen.pair("DGI", "I") == (*wen.pair("I", "I")[:3], 15.0)
    assert wen.pair("DGI", "H") == (50.0, 0.0, 7.5, 15.0)  # a head only pushes it
    assert wen.pair("DGI", "TGT") == wen.pair("T", "TGT") == wen.pair("DGI", "TGI")
    assert "DG" not in gm.MODELS["kim2022"].molecules
    assert gm.model_for(["DG"]) == "wen2025" and gm.model_for(["DG", "PL", "TG"]) == "wen2025"
    with pytest.raises(ValueError, match="one set"):
        gm.model_for(["DG", "PLS"])
    s = gm.bilayer({"PL": 4, "DG": 1}, size=40.0)
    names = np.asarray(s.residues["name"])
    n_pl, n_dg = (names == "PL").sum(), (names == "DG").sum()
    assert n_pl and n_dg and s.natoms == 4 * n_pl + 3 * n_dg
    assert len(s.table("angle_harm").values("fc")) == 2 * n_pl  # none of them DG's
    assert boonza.clusters(s, "resname DG and name G", cutoff=20.0).total == n_dg


def test_kim2027():
    """wen2025's phospholipid with a triglyceride and a diacylglycerol fitted to it, each
    bead type named for its molecule."""
    kim, wen = gm.MODELS["kim2027"], gm.MODELS["wen2025"]
    pl, dg, tg = (kim.molecules[n] for n in ("PL", "DG", "TG"))
    assert pl.beads == ("PLH", "PLI", "PLT", "PLT") and pl.names == ("PLH", "PLI", "PLT1", "PLT2")
    assert dg.beads == ("DGI", "DGT", "DGT") and dg.names == ("DGI", "DGT1", "DGT2")
    assert tg.beads == ("TGI", "TGT", "TGT", "TGT") and tg.names == ("TGI", "TGT1", "TGT2", "TGT3")
    # the phospholipid is wen2025's
    for a, b in (("H", "H"), ("I", "I"), ("T", "T"), ("H", "I"), ("H", "T"), ("I", "T")):
        assert kim.pair(f"PL{a}", f"PL{b}") == wen.pair(a, b)
    assert (pl.angle, pl.separation) == (1.0, 3)
    assert (tg.angle, tg.separation) == (dg.angle, dg.separation) == (None, 1)
    assert kim.mass == 200.0 and pl.mass is tg.mass is dg.mass is None  # every bead 200
    push = (50.0, 0.0, 7.5, 15.0)
    assert kim.pair("TGI", "TGI") == (50.0, 0.0, 7.0, 16.5)
    pull = pytest.approx((50.0, gm.B, 8.0, 16.5))
    assert kim.pair("TGI", "TGT") == kim.pair("TGT", "TGT") == pull
    assert kim.pair("PLI", "TGI") == pytest.approx((50.0, 0.75 * gm.B, 6.3, 16.5))
    assert kim.pair("PLT", "TGT") == kim.pair("PLT", "PLT")
    assert kim.pair("PLI", "TGT") == kim.pair("PLI", "PLT") == push
    assert kim.pair("PLT", "TGI") == kim.pair("TGI", "TGT")
    assert kim.pair("PLH", "TGI") == kim.pair("PLH", "TGT") == push
    # the diacylglycerol is the triglyceride's glycerol on two phospholipid tails
    assert kim.pair("DGI", "DGI") == kim.pair("TGI", "TGI") == kim.pair("DGI", "TGI")
    assert kim.pair("PLI", "DGI") == kim.pair("PLI", "TGI")
    assert kim.pair("PLH", "DGI") == push
    for t in kim.types:
        assert kim.pair("DGT", t) == kim.pair("PLT", "PLT" if t == "DGT" else t)
    assert kim.pair("DGI", "TGT") == kim.pair("DGI", "DGT") == kim.pair("PLT", "PLT")
    assert max(kim.pair(a, b)[3] for a in kim.types for b in kim.types) <= 16.5
    a, b, r0, rc = kim.pair("PLI", "TGI")
    for r in (3.0, r0, 0.5 * (r0 + rc), rc + 0.5):
        got = _two("kim2027", "PL", 1, "TG", 0, r)
        assert got == pytest.approx(_energy(a, b, r0, rc, r) * KT, abs=1e-6)
    # it is built only when it is named: PL and DG are wen2025's otherwise
    assert gm.model_for(["PL", "DG", "TG"]) == "wen2025"
    assert gm.model_for(["PL", "DG", "TG"], "kim2027") == "kim2027"
    with pytest.raises(ValueError, match="the kim2027 set has no PLS"):
        gm.model_for(["PL", "PLS"], "kim2027")
    s = gm.bilayer({"PL": 8, "DG": 1, "TG": 1}, size=60.0, model="kim2027")
    assert s.cts[0][gm.MODEL_KEY] == "kim2027" and np.allclose(s.atoms["mass"], 200.0)
    assert set(s.table("nonbonded").params["type"]) == set(kim.types)
    for name, mol in kim.molecules.items():
        ids = s.select(f"resname {name}").ids
        assert len(ids) and set(np.asarray(s.atoms["name"])[ids]) == set(mol.names)
    assert boonza.clusters(s, "resname TG and name TGI", cutoff=20.0).total == (
        np.asarray(s.residues["name"]) == "TG").sum()  # fmt: skip


def test_a_cross_pair_only_pushes():
    assert _two("wen2025", "PL", 1, "PL", 3, 9.0) == 0.0  # interface and tail, past r0
    assert _two("wen2025", "PL", 1, "PL", 3, 5.0) > 0.0
    assert _two("wen2025", "TG", 0, "PL", 3, 9.0) < 0.0  # glycerol and tail attract


def test_three_phospholipids_and_their_angles():
    for name, fc in (("PL", 1.0), ("PLS", 0.5), ("PLT", 2.0)):
        s = gm.bilayer({name: 1}, size=24.0)
        t = s.table("angle_harm")
        assert len(t) == 2 * s.nresidues
        assert np.allclose(t.values("fc"), fc * KT) and np.allclose(t.values("theta0"), 180.0)
        assert np.allclose(s.table("stretch_harm").values("fc"), 25 * KT)
    s = gm.bilayer({"PL": 1}, size=24.0, angle=1.5)
    assert np.allclose(s.table("angle_harm").values("fc"), 1.5 * KT)
    s = gm.bulk({"TG": 8})
    assert "angle_harm" not in s.tables  # a triglyceride has none


def test_beads_of_a_molecule_that_do_not_meet():
    """Wen's lipid meets none of its own beads; Kim's only skips the bonded ones."""
    wen = gm.bilayer({"PL": 1}, size=24.0)
    kim = gm.bilayer({"PLS": 1}, size=24.0)
    assert len(wen.table("exclusion")) == 6 * wen.nresidues
    assert len(kim.table("exclusion")) == 3 * kim.nresidues
    assert np.allclose(wen.atoms["mass"], 190.0) and np.allclose(kim.atoms["mass"], 200.0)
    for model in ("wen2025", "kim2022"):  # a triglyceride's are its bonded ones, in both
        tg = gm.bulk({"TG": 8}, model=model)
        assert len(tg.table("exclusion")) == 3 * 8
        assert np.allclose(tg.atoms["mass"], 200.0)  # and its beads weigh what Kim's do


def test_the_sets_do_not_mix():
    with pytest.raises(ValueError, match="one set's lipids"):
        gm.bilayer({"PL": 1, "PLS": 1}, size=24.0)
    with pytest.raises(ValueError, match="has no POPC"):
        gm.bilayer({"POPC": 1}, size=24.0)
    assert gm.model_for(["TG"]) == "wen2025"
    assert gm.model_for(["TG", "PLT", "PLS"]) == "kim2022"


def test_a_pair_the_model_does_not_set_is_refused():
    s = gm.bilayer({"PL": 1}, size=24.0)
    nb = s.table("nonbonded")
    kinds = list(nb.params["type"])
    nb.overrides.remove(kinds.index("H"), kinds.index("I"))
    with pytest.raises(ValueError, match="no parameters for the pairs H-I"):
        boonza.to_openmm(s)


def test_parameters_follow_the_temperature():
    cold, warm = (gm.bilayer({"PL": 1}, size=24.0, temperature=t) for t in (300.0, 330.0))
    for table, prop in (("stretch_harm", "fc"), ("angle_harm", "fc")):
        assert warm.table(table).values(prop)[0] == pytest.approx(
            1.1 * cold.table(table).values(prop)[0])  # fmt: skip
    assert warm.table("nonbonded").params["a"][0] == pytest.approx(
        1.1 * cold.table("nonbonded").params["a"][0])  # fmt: skip


def test_a_system_knows_the_temperature_it_was_built_for(tmp_path):
    """The kT are turned into kcal/mol at one temperature, which the system records and a
    DMS file keeps; one written before it did is read from its bonds and tails."""
    for t in (298.0, 310.0):
        s = gm.bilayer({"PL": 9, "DG": 1}, size=40.0, temperature=t)
        assert gm.temperature_of(s) == t
        boonza.save(s, tmp_path / f"{t:g}.dms")
        back = boonza.load(tmp_path / f"{t:g}.dms")
        assert gm.temperature_of(back) == t
        assert back.cts[0][gm.MODEL_KEY] == "wen2025"
        for ct in back.cts:  # as a file written before the record was
            del ct[gm.TEMPERATURE_KEY]
        assert gm.temperature_of(back) == pytest.approx(t)
    old = gm.bulk({"TG": 8}, model="kim2022", temperature=300.0)
    for ct in old.cts:
        del ct[gm.TEMPERATURE_KEY]
    assert gm.temperature_of(old) == pytest.approx(300.0)
    # a tail that is neither set's is not guessed at
    ff = gm.forcefield("wen2025")
    ff.pair("T", "T", a=40.0)
    odd = gm.bilayer({"PL": 1}, size=24.0, model=ff)
    assert gm.temperature_of(odd) == gm.TEMPERATURE  # recorded, so known
    for ct in odd.cts:
        del ct[gm.TEMPERATURE_KEY]
    with pytest.raises(ValueError, match="build it again"):
        gm.temperature_of(odd)
    with pytest.raises(ValueError, match="not a GrimeMadsen system"):
        gm.temperature_of(boonza.System())


def test_dms_keeps_the_force_field(tmp_path):
    s = gm.bilayer({"PL": 9, "TG": 1}, size=40.0)
    before = boonza.openmm_energies(s, nonbonded_method="CutoffPeriodic")
    boonza.save(s, tmp_path / "m.dms")
    back = boonza.load(tmp_path / "m.dms")
    assert back.nonbonded_info.vdw_funct == "soft_cosine"
    after = boonza.openmm_energies(back, nonbonded_method="CutoffPeriodic")
    assert after["total"] == pytest.approx(before["total"], abs=1e-6)
    assert before["nonbonded"] < 0  # a lattice of lipids already holds together


def test_what_is_built():
    s = gm.bilayer({"PL": 1}, size=64.0, area_per_lipid=64.0)
    assert s.nresidues == 128 and s.natoms == 512
    z = s.positions[:, 2].reshape(-1, 4)
    mid = s.cell[2, 2] / 2
    assert (np.abs(z[:, 3] - mid) < np.abs(z[:, 0] - mid)).all()  # tails in, heads out
    assert (z[:, 0] > mid).sum() == 64
    v = gm.vesicle({"PLS": 49, "TG": 1}, radius=60.0)
    names = np.asarray(v.residues["name"])
    assert set(names) == {"PLS", "TG"} and 0.01 < (names == "TG").mean() < 0.03
    r = np.linalg.norm(v.positions - np.diag(v.cell) / 2, axis=1).reshape(-1, 4)
    outer = r[:, 0] > r[:, 3]
    assert outer.sum() > (~outer).sum() > 0  # the outer leaflet holds more
    b = gm.bulk({"TG": 30})
    assert b.nresidues == 30 and np.linalg.det(b.cell) / 30 == pytest.approx(7.5**2 * 30)


def test_a_bilayer_holds_and_has_a_tension_to_measure():
    s = gm.bilayer({"PL": 1}, size=48.0)
    sim = gm.simulation(s, platform="CPU", seed=3)
    warm_up(sim, gm.TEMPERATURE, gm.WARM_UP, steps=100)
    sim.step(400)
    xyz, cell = boonza.omm.state(sim, s)
    z = xyz[:, 2].reshape(-1, 4)
    assert np.ptp(z) < 80.0  # still one membrane: no lipid has left it
    assert np.isfinite(gm.area_derivative(sim))
    none = boonza.clusters(s, "resname TG and name G", cutoff=20.0)  # no triglyceride here
    assert len(none) == 0 and none.total == 0 and none.share() == 0.0
    t = boonza.clusters(
        gm.bulk({"TG": 27}), "resname TG and name G", cutoff=20.0
    )  # and nothing but, there
    assert t.sizes.tolist() == [27] and t.share() == 1.0 and len(t.unclustered) == 0


def test_a_bead_has_a_size_to_draw():
    """The viewer asks every particle its radius: half of r0 with its own kind."""
    from boonza.sites import particle_radii
    from boonza.viewer.session import Session

    s = gm.bilayer({"PL": 9, "TG": 1}, size=40.0)
    r = particle_radii(s, np.arange(4))
    assert r.tolist() == pytest.approx([3.75, 3.15, 3.75, 3.75])  # H, I, T, T
    topo = Session(s).topology()
    assert len(topo["names"]) == s.natoms if "names" in topo else topo


def test_a_force_field_of_your_own():
    """gm.forcefield: a copy of a set whose pairs and lipids can be changed, handed to
    the builders; the sets boonza comes with stay as they are."""
    ff = gm.forcefield("wen2025")
    before = gm.MODELS["wen2025"].pair("TGI", "TGT")
    assert ff.pair("TGT", "TGI", r0=7.0, rc=16.5) == (before[0], before[1], 7.0, 16.5)
    assert ff.pair("TGI", "TGT")[2:] == (7.0, 16.5)  # either order, one entry
    assert gm.MODELS["wen2025"].pair("TGI", "TGT") == before
    assert ff.pair("NEW", "T", b=0.1) == (50.0, 0.1, 7.5, 15.0)  # from the push alone
    with pytest.raises(ValueError, match="under rc"):
        ff.pair("T", "T", r0=20.0)
    # a lipid with a mass for each bead, a bond and an angle of its own
    ff.add_lipid("XL", ["H", "NEW", "T", "T"], angle=[(120.0, 2.0), 1.0], exclude=1,
                 mass=[100.0, 150.0, 190.0, 190.0], bonds=[(5.0, 30.0), None, None])  # fmt: skip
    assert ff.molecules["XL"].names == ("H", "NEW", "T1", "T2")
    assert "XL" not in gm.MODELS["wen2025"].molecules
    with pytest.raises(ValueError, match="one value or 4"):
        ff.add_lipid("BAD", ["H", "I", "T", "T"], mass=[1.0, 2.0])
    s = gm.bilayer({"PL": 3, "XL": 1}, size=40.0, model=ff)
    names = np.asarray(s.residues["name"])[np.asarray(s.atoms["residue"])]
    xl = np.flatnonzero(names == "XL")[:4]
    assert np.asarray(s.atoms["mass"])[xl].tolist() == [100.0, 150.0, 190.0, 190.0]
    kt = gm.KB * gm.TEMPERATURE

    def kinds(table, first):  # the (first, strength in kT) pairs a table holds
        t = s.table(table)
        pairs = zip(t.values(first).round(3), (t.values("fc") / kt).round(3), strict=True)
        return sorted({(float(a), float(b)) for a, b in pairs})

    assert kinds("stretch_harm", "r0") == [(5.0, 30.0), (7.5, 25.0)]
    assert kinds("angle_harm", "theta0") == [(120.0, 2.0), (180.0, 1.0)]
    # exclude=1: its 1-3 pairs meet; the phospholipid's do not
    excluded = {tuple(sorted(p)) for p in s.table("exclusion").atoms.tolist()}
    assert (xl[0], xl[2]) not in excluded and (xl[0], xl[1]) in excluded
    assert (
        boonza.clusters(s, "resname XL", cutoff=20.0).total
        == (np.asarray(s.residues["name"]) == "XL").sum()
    )
    assert math.isfinite(boonza.openmm_energies(s)["nonbonded"])
    with pytest.raises(ValueError, match="has no PLS"):
        gm.bilayer({"PLS": 1}, model=ff)
    # kim2022 the same way: its own lipids and pairs, changed in a copy
    kim = gm.forcefield("kim2022")
    assert kim.pair("H", "H", a=30.0) == (30.0, 0.0, 4.5, 15.0)
    kim.add_lipid("PLM", ["H", "I", "T", "T"], angle=1.0, exclude=1)
    mixed = gm.bilayer({"PLS": 2, "PLM": 1, "TG": 1}, size=40.0, model=kim)
    assert set(np.asarray(mixed.residues["name"])) == {"PLS", "PLM", "TG"}
    assert gm.MODELS["kim2022"].pair("H", "H")[0] == 25.0
    plain = gm.bilayer({"PLS": 1}, size=40.0)
    same = gm.bilayer({"PLS": 1}, size=40.0, model=gm.forcefield("kim2022"))
    assert boonza.openmm_energies(same) == pytest.approx(boonza.openmm_energies(plain))
    # the builder's angle still replaces every strength, keeping each angle's rest value
    s = gm.bulk({"XL": 4}, model=ff, angle=3.0)
    assert kinds("angle_harm", "theta0") == [(120.0, 3.0), (180.0, 3.0)]


@pytest.mark.slow
def test_a_tube_and_its_axial_barostat():
    """gm.tube: a bilayer rolled about z, the outer leaflet holding more; coupling="axial"
    changes the box along z alone."""
    s = gm.tube({"PL": 1}, radius=60.0, length=80.0)
    lx, ly, lz = np.diag(s.cell)
    assert lz == 80.0 and lx == ly > 2 * 60.0
    names = np.asarray(s.atoms["name"])
    xy = s.positions[:, :2] - [lx / 2, ly / 2]
    head, end = np.linalg.norm(xy[names == "H"], axis=1), np.linalg.norm(xy[names == "T2"], axis=1)
    outer = head > end
    assert 0.55 < outer.mean() < 0.75  # 75:45, the two radii half a lipid off the middle
    assert abs(np.median(head[outer]) - 90.0) < 5 and abs(np.median(head[~outer]) - 30.0) < 5
    with pytest.raises(ValueError, match="radius"):
        gm.tube({"PL": 1}, radius=20.0)
    sim = gm.simulation(s, coupling="axial", platform="CPU")
    warm_up(sim, gm.TEMPERATURE, gm.WARM_UP, steps=20, iterations=200)
    sim.step(600)
    _, cell = boonza.omm.state(sim)
    assert cell[0, 0] == lx and cell[1, 1] == ly and cell[2, 2] != lz
    with pytest.raises(ValueError, match="axial"):
        gm.simulation(s, coupling="z")


def _lone(model, name, at, edge=400.0):
    """A system of ``name`` molecules, straight along z, their first beads at ``at``, in
    a cubic box ``edge`` Å on a side."""
    down = gm.templates(model)[name].xyz
    return gm.build([(name, down - down[0] + np.asarray(p, float)) for p in at],
                    cell=[edge] * 3, model=model)  # fmt: skip


def test_clusters_are_all_of_them_largest_first_and_what_is_in_none():
    """boonza.clusters of triglyceride glycerols: every cluster with its size, share and
    shape, and the rest."""
    line = [[20.0 + 10.0 * k, 50.0, 50.0] for k in range(6)]  # six in a row, 10 Å apart
    disc = [[200.0 + 12.0 * i, 200.0 + 12.0 * j, 300.0] for i in range(3) for j in range(3)][:5]
    pair = [[395.0, 300.0, 100.0], [5.0, 300.0, 100.0]]  # together across the box's edge
    alone = [[100.0, 300.0, 300.0], [300.0, 100.0, 200.0], [300.0, 300.0, 50.0]]
    s = _lone("wen2025", "TG", [*alone[:1], *pair, *line, *disc, *alone[1:]])
    found = boonza.clusters(s, "resname TG and name G", cutoff=15.0)
    assert found.total == 16 and found.sizes.tolist() == [6, 5, 2] and len(found) == 3
    assert found[0].size == 6 and found[1].size == 5 and found.clustered == 13
    assert found.shares == pytest.approx([6 / 16, 5 / 16, 2 / 16]) and found.share() == 6 / 16
    assert found.size(2) == 2 and found.size(7) == 0 and found.share(7) == 0.0
    assert found.unclustered.tolist() == [0, 14, 15] and found.unclustered_share == 3 / 16
    assert found[0].residues.tolist() == [3, 4, 5, 6, 7, 8] and len(found[0].atoms) == 24
    # the pair is 10 Å apart through the edge, and is made whole: not 390 Å long
    assert np.ptp(found[2].xyz[:, 0]) == pytest.approx(10.0)
    assert found[2].radii[0] < 25.0 and not found[2].wraps.any()
    # only heads on a line are a line; with their tails the six are a slab on its edge
    heads = Cluster(found[0].residues, found[0].atoms[::4], found[0].xyz[::4], 16)
    assert heads.anisotropy == pytest.approx(1.0) and heads.radii[1:] == pytest.approx([0, 0])
    assert heads.radius_of_gyration == pytest.approx(np.std(10.0 * np.arange(6)))
    assert found[0].radii[0] > found[0].radii[1] > found[0].radii[2] == pytest.approx(0.0)
    # a bigger cutoff joins more, a bigger minimum counts fewer as clusters
    assert boonza.clusters(s, "resname TG and name G", cutoff=5.0).sizes.tolist() == []
    assert boonza.clusters(s, "resname TG and name G", cutoff=15.0, minimum=5).sizes.tolist() == [
        6,
        5,
    ]
    assert len(boonza.clusters(s, "resname TG and name G", cutoff=15.0, minimum=5).unclustered) == 5
    assert boonza.clusters(s, "resname TG and name G", cutoff=15.0, minimum=1).sizes.tolist() == [
        6,
        5,
        2,
        1,
        1,
        1,
    ]
    # a frame of a run in place of the system's own positions
    moved = s.positions.copy()
    moved[:4] += np.array(pair[1]) + [0.0, 8.0, 0.0] - alone[0]  # a lone one, to beside the pair
    assert boonza.clusters(s, "resname TG and name G", moved, cutoff=15.0).sizes.tolist() == [
        6,
        5,
        3,
    ]
    # frames give one Clusters each; a molecule stands at the centre of the atoms picked
    both = boonza.clusters(s, "resname TG and name G", np.stack([s.positions, moved]), cutoff=15.0)
    assert [c.sizes.tolist() for c in both] == [[6, 5, 2], [6, 5, 3]]
    assert boonza.clusters(s, "resname TG", cutoff=15.0).sizes.tolist() == [6, 5, 2]  # lying alike
    assert np.ptp(boonza.clusters(s, "resname TG", cutoff=15.0)[2].xyz[:, 0]) == pytest.approx(10.0)
    some = boonza.clusters(
        s, s.select("resname TG and name G").ids[1:6], cutoff=15.0
    )  # pair, half line
    assert some.sizes.tolist() == [3, 2] and some.total == 5 and some.unclustered.tolist() == []
    heavy = boonza.clusters(s, "resname TG", cutoff=15.0, weights="mass")  # centres of mass
    assert heavy.sizes.tolist() == [6, 5, 2]
    assert boonza.clusters(s, np.zeros(0, int), cutoff=15.0).total == 0


def test_a_cluster_that_reaches_round_to_its_own_image_wraps_the_box():
    """A row across the box, joined through its edge, wraps the box along the row; a
    sheet wraps it both ways; a row with a gap through the edge wraps nothing."""

    def wraps(at):
        s = _lone("wen2025", "TG", at, edge=100.0)
        return boonza.clusters(s, "resname TG and name G", cutoff=15.0)[0].wraps.tolist()

    row = [[5.0 + 10.0 * k, 50.0, 30.0] for k in range(10)]  # 95 to 5 is 10 Å through the edge
    assert wraps(row) == [True, False, False]
    assert wraps([[y, x, z] for x, y, z in row]) == [False, True, False]
    assert wraps(row[:8]) == [False, False, False]  # 75 to 5 is 30 Å
    sheet = [[5.0 + 10.0 * i, 5.0 + 10.0 * j, 30.0] for i in range(10) for j in range(10)]
    assert wraps(sheet) == [True, True, False]


def test_a_bilayer_of_counted_molecules():
    """numbers=True: upper and lower are counts, as for martini.bilayer -- each leaflet
    gets exactly what it asks for, and the box is the square the larger one covers."""
    s = gm.bilayer({"PL": 45, "TG": 5}, {"PL": 40}, numbers=True, temperature=298.0)
    head = s.positions[s.select("resname PL and name H").ids, 2]
    glycerol = s.positions[s.select("resname TG and name G").ids, 2]
    mid = s.positions[s.select("resname PL").ids, 2].mean()
    assert ((head > mid).sum(), (head < mid).sum()) == (45, 40)
    assert ((glycerol > mid).sum(), (glycerol < mid).sum()) == (5, 0)
    assert s.cell[0, 0] == s.cell[1, 1] == pytest.approx(np.sqrt(50 * gm.AREA_PER_LIPID))
    with pytest.raises(ValueError, match="leave it out"):
        gm.bilayer({"PL": 10}, numbers=True, size=60.0)
    with pytest.raises(ValueError, match="whole"):
        gm.bilayer({"PL": 9.5}, numbers=True)
    with pytest.raises(ValueError, match="protein"):
        gm.bilayer({"PL": 100}, numbers=True, protein=gm.seipin())


def test_a_trilayer_holds_its_molecules_between_the_leaflets():
    """between/separation, as for martini.bilayer: the leaflets that far apart, and as
    many molecules between them as the space holds at BEAD_VOLUME a bead -- a lipid
    droplet's surface.  gm.membrane("trilayer") is the same build."""
    s = gm.bilayer({"PL": 1}, size=60.0, between={"TG": 1}, separation=60.0, seed=1)
    lx, ly, lz = np.diag(s.cell)
    assert lz == pytest.approx(2 * 4 * gm.LENGTH + 60.0 + 100.0)
    mid = lz / 2
    tg = s.positions[s.select("resname TG").ids, 2] - mid
    pl = s.positions[s.select("resname PL").ids, 2] - mid
    assert np.abs(tg).max() <= 30.0 + 1e-6 < np.abs(pl).min()
    count = len(s.select("resname TG and name G"))
    assert count == pytest.approx(lx * ly * 60.0 / (4 * gm.BEAD_VOLUME), rel=0.15)
    head = s.positions[s.select("resname PL and name H").ids, 2] - mid
    assert (head > 0).sum() == (head < 0).sum() == len(head) // 2
    built = gm.membrane("trilayer", {"PL": 1}, size=60.0, between={"TG": 1}, separation=60.0,
                        seed=1)  # fmt: skip
    assert np.allclose(built.positions, s.positions)
    with pytest.raises(ValueError, match="give both"):
        gm.bilayer({"PL": 1}, size=60.0, separation=60.0)
    with pytest.raises(ValueError, match="less than a molecule"):
        gm.bilayer({"PL": 1}, size=60.0, between={"TG": 1}, separation=10.0)


def test_gm_and_martini_take_a_membrane_the_same_way():
    """gm.membrane checks what each shape takes as martini.membrane does -- one check,
    written once -- and passes the rest to the builder."""
    import inspect

    from boonza import martini as mt

    flat = inspect.signature(gm.membrane).parameters
    named = inspect.signature(mt.membrane).parameters
    assert [k for k in flat] == [k for k in named if k != "lipid_itps"]
    for shape, kwargs, match in [("vesicle", {"between": {"TG": 1}}, "make a trilayer"),
                                 ("trilayer", {}, "neutral lipids between"),
                                 ("bilayer", {"spacing": 30.0}, "flat membrane"),
                                 ("vesicle", {"numbers": True}, "given as shares"),
                                 ("disc", {}, "one of")]:  # fmt: skip
        with pytest.raises(ValueError, match=match):
            gm.membrane(shape, {"PL": 1}, **kwargs)
    s = gm.membrane("bilayer", {"PL": 30}, numbers=True, seed=2)
    assert np.allclose(s.positions, gm.bilayer({"PL": 30}, numbers=True, seed=2).positions)


def test_spacing_shares_a_vesicle_between_its_leaflets():
    """spacing: how far apart the leaflets' middles are, where each is given its lipids
    -- more of it, more outside and fewer inside.  SPACING by default."""

    def leaflets(**kw):
        v = gm.vesicle({"PL": 1}, radius=80.0, padding=20.0, **kw)
        head = v.positions[v.select("name H").ids] - np.diag(v.cell) / 2
        r = np.linalg.norm(head, axis=1)
        return int((r > 80.0).sum()), int((r < 80.0).sum())

    plain, wide = leaflets(), leaflets(spacing=50.0)
    assert plain == leaflets(spacing=gm.SPACING)
    assert wide[0] > plain[0] and wide[1] < plain[1]


def test_anisotropy_tells_a_ball_a_disc_and_a_line():
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(20000, 3))
    for scale, kappa2 in (([1, 1, 1], 0.0), ([1, 1, 0], 0.25), ([1, 0, 0], 1.0)):
        c = Cluster(np.arange(1), np.arange(len(ball)), ball * scale, 1)
        assert c.anisotropy == pytest.approx(kappa2, abs=0.01)


def test_a_pair_of_protein_beads_built_close_pushes_only_inside_that_distance():
    """pair_soft is LAMMPS's soft, a (1 + cos(pi r / rc)), and gm.soft the same pair in
    the model's own table."""
    kt = KT
    for a, rc, r in ((25.0, 6.0, 2.0), (25.0, 6.0, 5.9), (25.0, 6.0, 6.5), (10.0, 4.0, 0.5)):
        s = boonza.System()
        s.add_atoms(2, name=["A", "B"], anum=0, pos=[[0.0, 0.0, 0.0], [r, 0.0, 0.0]], mass=200.0)
        t = s.add_table_from_schema("pair_soft")
        t.add_terms(np.array([[0, 1]]), np.array([t.params.add_param(a=a * kt, rc=rc)]))
        want = a * kt * (1 + math.cos(math.pi * r / rc)) if r < rc else 0.0
        assert boonza.openmm_energies(s)["pair_soft"] == pytest.approx(want, abs=1e-6)
        ff = gm.forcefield("kim2022")
        ff.pair("H", "H", *gm.soft(a, rc))
        assert _two(ff, "PLS", 0, "PLS", 0, r) == pytest.approx(want, abs=1e-4)


def test_a_protein_is_a_network_and_beads_that_meet_the_lipids_their_own_way():
    """gm.Protein, gm.henm, gm.links and what gm.build makes of them."""
    xyz = np.array([[0.0, 0, 0], [5.0, 0, 0], [10.0, 0, 0], [0.0, 9, 0], [5.0, 9, 0], [10.0, 9, 0]])
    one = [(1, 2, 5.0, 2.0), (2, 3, 5.0, 4.0), ("Atom", "I", "R0", "K")][:2]
    net = gm.henm(one, copies=2)
    assert [(i, j) for i, j, _, _ in net] == [(0, 1), (1, 2), (3, 4), (4, 5)]
    assert net[1][3] == pytest.approx(4.0 / KT)  # kcal/mol/Å² at 310 K, in kT
    names = ["X", "X", "Y"] * 2
    tie = gm.links(xyz, names, [("X", "X")], cutoff=9.5, k=0.1, skip=net)
    assert [(i, j) for i, j, _, _ in tie] == [(0, 3), (1, 4)]  # not 0-1, which is joined
    assert tie[0][2] == pytest.approx(9.0) and tie[0][3] == pytest.approx(0.1 / KT)
    p = gm.Protein("TOY", tuple(names), (1, 2, 3, 1, 2, 3), tuple("AAABBB"),
                   ("PX", "PX", "PY") * 2, xyz, tuple(net + tie),
                   {("PX", "T"): (25.0, gm.B, 7.5, 15.0)})  # fmt: skip
    assert p.close() == [(2, 5, 9.0)] or [(i, j) for i, j, _ in p.close()] == []
    lipid = gm.templates("kim2022")["PLS"].xyz + [50.0, 50.0, 50.0]
    s = gm.build([("PLS", lipid)], cell=[100.0] * 3, model="kim2022", proteins=[(p, xyz)])
    assert [c.name for c in s.chains] == ["L", "A", "B"] and s.natoms == 10
    assert np.asarray(s.residues["name"]).tolist() == ["PLS"] + ["TOY"] * 6
    kinds = np.asarray(s.table("nonbonded").params["type"]).tolist()
    assert {"H", "I", "T", "PX", "PY"} <= set(kinds)
    assert len(s.table("stretch_harm")) == 3 + 6
    assert s.nbonds == 3 + 4  # the chains are drawn, the ties between them are not
    # the set itself was not given the protein's types
    assert gm.MODELS["kim2022"].kinds == () and ("PX", "T") not in gm.MODELS["kim2022"].pairs
    with pytest.raises(ValueError, match="one row"):
        gm.build([], model="kim2022", proteins=[(p, xyz[:3])])
    with pytest.raises(ValueError, match="each bead"):
        gm.Protein("BAD", ("X",), (1, 2), ("A",), ("P",), xyz[:1], (), {})


def test_seipin_is_what_was_simulated():
    """gm.seipin against the LAMMPS input it was taken from: the beads, the network's
    2,048 springs, and the kinds the lipids meet."""
    p = gm.seipin()
    assert len(p.names) == 756 and p.names.count("CBE") == 660 and len(p.bonds) == 2048
    assert sorted(set(p.chains)) == [*"ABCDEFGHIJK", "R"] and p.chains.count("R") == 96
    assert {k: p.kinds.count(k) for k in dict.fromkeys(p.kinds)} == {
        "PI": 44, "PT": 88, "P0": 506, "PG": 22, "BH": 48, "BT": 48}  # fmt: skip
    strengths = sorted(round(fc * KT, 3) for _, _, _, fc in p.bonds)
    assert strengths.count(0.1) == 480 and strengths.count(15.401) == 72  # ties, held lipids
    assert len(p.close()) == 75
    hold, pull = (25.0, 1.5 * gm.B, 7.5, 15.0), (25.0, gm.B, 7.5, 15.0)
    assert p.meets[("PI", "H")] == hold and p.meets[("PT", "T")] == pull
    assert p.meets[("PT", "TGT")] == hold and p.meets[("PG", "TGI")] == hold
    assert p.meets[("P0", "T")] == gm.soft(25.0, 4.0) and ("BH", "H") not in p.meets
    # its frame: the axis is z, the transmembrane beads about the membrane's middle
    tm = np.array([k in ("PI", "PT") for k in p.kinds])
    assert abs(p.xyz[tm, 2].mean()) < 5.0 and abs(p.xyz[tm, :2].mean(0)).max() < 1.0
    assert np.hypot(*p.xyz[tm, :2].T).mean() == pytest.approx(p.radius, abs=2.0)
    # built as it is, it is at rest but for the network's own strain
    s = gm.build([], model="kim2022", proteins=[(p, p.xyz)])
    e = boonza.openmm_energies(s)
    assert e["pair_soft"] == pytest.approx(0.0, abs=1e-6) and e["nonbonded"] == 0.0
    assert e["stretch_harm"] == pytest.approx(513.08, abs=0.05)
    assert len(s.table("pair_soft")) == 75 and len(s.table("exclusion")) == 2048 + 75


@pytest.mark.slow
def test_seipin_sits_in_a_membrane_and_in_a_vesicle():
    p = gm.seipin()
    bare = gm.bilayer({"PLS": 49, "TG": 1}, size=240.0)
    s = gm.bilayer({"PLS": 49, "TG": 1}, size=240.0, protein=p)
    names = np.asarray(s.residues["name"])
    removed = len(bare.residues) - (names != "SEI").sum()
    assert 0 < removed < 500 and (names == "SEI").sum() == 660 + 24
    held = np.asarray(s.atoms["residue"])
    protein = np.isin(held, np.flatnonzero(names == "SEI"))
    from scipy.spatial import cKDTree

    gap = cKDTree(s.positions[protein]).query(s.positions[~protein])[0].min()
    assert gap > 6.0  # every lipid that was in its way is gone
    mid = s.cell[2, 2] / 2
    tm = np.isin(np.asarray(s.table("nonbonded").params["type"])[s.table("nonbonded").param_ids],
                 ["PI", "PT"])  # fmt: skip
    assert abs(s.positions[tm, 2].mean() - mid) < 5.0
    sim = gm.simulation(s, platform="CPU", seed=1)
    warm_up(sim, gm.TEMPERATURE, gm.WARM_UP, steps=50, iterations=300)
    sim.step(300)
    xyz, _ = boonza.omm.state(sim)
    ring = np.array([k == "CBE" for k in p.names])
    start, now = s.positions[protein][ring], xyz[protein][ring]
    moved = now - now.mean(0) - (start - start.mean(0))
    assert np.isfinite(xyz).all() and np.sqrt((moved**2).sum(1).mean()) < 8.0  # still a ring
    v = gm.vesicle({"PLS": 1}, radius=150.0, protein=p)
    vn = np.asarray(v.residues["name"])[np.asarray(v.atoms["residue"])]
    r = np.linalg.norm(v.positions - np.diag(v.cell) / 2, axis=1)
    tmv = np.zeros(v.natoms, bool)
    tmv[np.flatnonzero(vn == "SEI")[tm[protein]]] = True
    assert r[tmv].mean() == pytest.approx(150.0, abs=5.0)  # across the midsurface
    assert r[(vn == "SEI") & ~tmv].mean() < 150.0  # and the rest of it inside
