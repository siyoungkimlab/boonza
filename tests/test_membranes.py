"""boonza.membrane and its shapes: one call for a membrane in every model."""

import numpy as np
import pytest

import boonza

pytest.importorskip("openmm")

#: each model, and lipids it has
MODELS = [
    ("martini3", {"POPC": 18, "CHOL": 2}),
    ("martini3.lipidome", {"POPC": 18, "CHOL": 2}),
    ("martini2", {"POPC": 18, "CHOL": 2}),
    ("wen2025", {"PL": 18, "TG": 2}),
    ("kim2027", {"PL": 18, "DG": 1, "TG": 1}),
]


def _lipids(built) -> int:
    if hasattr(built, "lipids"):  # Martini's, beside its water and ions
        return sum(n for _, n, _ in built.lipids)
    return built.nresidues


@pytest.mark.parametrize(("model", "lipids"), MODELS)
def test_a_bilayer_in_every_model_is_as_square_as_asked(model, lipids):
    """Counted out, the box is the square the larger leaflet covers; one size is a
    square too, and only an (x, y) makes it otherwise."""
    counted = boonza.bilayer(lipids, model=model, numbers=True)
    lx, ly = np.diag(np.asarray(counted.cell))[:2]
    assert lx == pytest.approx(ly) and _lipids(counted) == 2 * sum(lipids.values())
    shares = {name: n / sum(lipids.values()) for name, n in lipids.items()}
    square = boonza.bilayer(shares, model=model, size=60.0)
    assert np.diag(np.asarray(square.cell))[:2] == pytest.approx([60.0, 60.0])
    wide = boonza.bilayer(shares, model=model, size=(70.0, 50.0))
    assert np.diag(np.asarray(wide.cell))[:2] == pytest.approx([70.0, 50.0])


def test_the_shape_is_checked_once_for_every_model():
    for shape, kwargs, match in [("vesicle", {"between": {"TG": 1}}, "make a trilayer"),
                                 ("trilayer", {}, "neutral lipids between"),
                                 ("bilayer", {"spacing": 30.0}, "flat membrane"),
                                 ("vesicle", {"numbers": True}, "given as shares"),
                                 ("vesicle", {}, "built to a radius"),
                                 ("tube", {"radius": 60.0}, "built to a length"),
                                 ("disc", {}, "one of")]:  # fmt: skip
        with pytest.raises(ValueError, match=match):
            boonza.membrane(shape, {"PL": 1}, model="wen2025", **kwargs)
    with pytest.raises(ValueError, match="not 'martini4'"):
        boonza.bilayer({"POPC": 1}, model="martini4")
    s = boonza.membrane("bilayer", {"PL": 30}, model="kim2027", numbers=True, seed=2)
    same = boonza.bilayer({"PL": 30}, model="kim2027", numbers=True, seed=2)
    assert np.allclose(s.positions, same.positions)
    t = boonza.membrane("trilayer", {"PL": 1}, model="kim2027", size=60.0, between={"TG": 1},
                        separation=60.0, seed=1)  # fmt: skip
    u = boonza.bilayer({"PL": 1}, model="kim2027", size=60.0, between={"TG": 1},
                       separation=60.0, seed=1)  # fmt: skip
    assert np.allclose(t.positions, u.positions)


def test_a_model_of_ones_own_builds_as_a_set_does():
    """A changed GrimeMadsen set is a model as the sets are, and a Martini set's files can
    be given as others."""
    from boonza import grimemadsen as gm
    from boonza import martini as mt

    ff = gm.forcefield("kim2027")
    ff.pair("PLI", "TGI", b=0.5 * gm.B)
    s = boonza.bilayer({"PL": 9, "TG": 1}, model=ff, size=40.0)
    assert s.cts[0][gm.MODEL_KEY] == "kim2027, changed"
    files = mt.lipid_files("martini3")
    a = boonza.bilayer({"POPC": 1}, model="martini3", size=40.0)
    b = boonza.bilayer({"POPC": 1}, model="martini3", size=40.0, lipid_itps=files)
    assert np.allclose(a.positions, b.positions)
