"""A kinase's well-known segments (boonza.kinase_regions) on ABL1, whose residues are textbook:
Gly249-Gly254, Lys271, Glu286, Thr315 (the gatekeeper imatinib resistance mutates),
His361-Asn368, Asp381-Gly383, and an activation loop that ends at the APE of 407-409.
"""

from pathlib import Path

import pytest

import boonza
from boonza import kinase_regions as kr
from boonza.kinase_regions import REGIONS, find_kinases, kinase_regions

DATA = Path(__file__).parent / "data"
# ABL1 229-500, the kinase domain
ABL = (
    "SPNYDKWEMERTDITMKHKLGGGQYGEVYEGVWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHPNLVQLLGVCTREPP"
    "FYIITEFMTYGNLLDYLRECNRQEVNAVVLLYMATQISSAMEYLEKKNFIHRDLAARNCLVGENHLVKVADFGLSRLMTGDT"
    "YTAHAGAKFPIKWTAPESLAYNKFSIKSDVWAFGVLLWEIATYGMSPYPGIDLSQVYELLEKDYRMERPEGCPEKVYELMRA"
    "CWQWNPSDRPSFAEIHQAFETMFQE"
)
ABL_REGIONS = {"gly": (249, 254), "lys": (271, 271), "gatekeeper": (315, 315), "hinge": (316, 318),
               "catalytic": (361, 368), "dfg": (381, 383), "aloop": (384, 409)}  # fmt: skip


def numbered(regions, first=229):
    return {key: (a + first, b + first - 1) for key, (a, b) in regions.items()}


def test_the_segments_of_abl_are_where_the_textbook_has_them():
    (dom,) = find_kinases(ABL)
    assert dom["like"] == "ABL1" and list(dom["regions"]) == [key for key, _ in REGIONS]
    got = numbered(dom["regions"])
    assert {key: got[key] for key in ABL_REGIONS} == ABL_REGIONS
    # without a structure, helix C is six residues either side of its glutamate (286)
    assert got["alphac"] == (280, 292)


def test_a_kinase_that_is_not_a_reference_is_read_from_its_relatives(monkeypatch):
    others = tuple(r for r in kr._REFERENCES if r[0] != "ABL1")
    monkeypatch.setattr(kr, "_REFERENCES", others)
    (dom,) = find_kinases(ABL)
    got = numbered(dom["regions"])
    assert dom["like"] != "ABL1"
    assert {key: got[key] for key in ABL_REGIONS} == ABL_REGIONS


@pytest.mark.slow
def test_every_reference_has_the_residues_it_is_annotated_with():
    for name, gly, k, e, gk, seq in kr._REFERENCES:
        assert seq[k] == "K" and seq[e] == "E" and gly < k < e < gk < len(seq) - 8, name
        (dom,) = find_kinases(seq + "A" * 16 + "DFG")  # the reference ends with its catalytic loop
        assert dom["like"] == name and dom["regions"]["gatekeeper"] == (gk, gk + 1), name
        assert dom["regions"]["lys"] == (k, k + 1) and "aloop" not in dom["regions"], name


def test_helix_c_takes_its_ends_from_the_secondary_structure():
    e = 286 - 229
    ss = ["C"] * len(ABL)
    ss[e - 3 : e + 5] = "H" * 8
    (dom,) = find_kinases(ABL, ss)
    assert dom["regions"]["alphac"] == (e - 3, e + 5)
    ss[e] = "C"  # the glutamate not in a helix: the helix is not read from it
    assert find_kinases(ABL, ss)[0]["regions"]["alphac"] == (e - 6, e + 7)


def test_a_protein_that_is_no_kinase_has_no_segments():
    other = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
    assert find_kinases(other) == []
    assert kinase_regions(boonza.load(DATA / "1LYZ.pdb")) == []


def test_a_structure_gives_the_residues_of_each_segment():
    s = boonza.load(DATA / "2HYY_A.pdb.gz")
    (dom,) = kinase_regions(s)
    resid = s.residues["resid"]
    got = {key: (int(resid[rs[0]]), int(resid[rs[-1]])) for key, rs in dom["regions"].items()}
    assert {key: got[key] for key in ABL_REGIONS} == ABL_REGIONS
    assert s.chains["name"][dom["chain"]] == "A"
    assert all(s.residues["chain"][r] == dom["chain"] for rs in dom["regions"].values() for r in rs)
