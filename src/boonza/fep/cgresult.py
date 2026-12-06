"""boonza fep result on a mutation scan: every variant's ddG of binding, in one table.

A mutation edge's ``ddG = dG(complex) - dG(solvent)``: what swapping the residue
does to the peptide's binding, the solvent leg standing for the unbound peptide
in water.  Each repeat of each leg is analyzed on its own
(:mod:`boonza.fep.analysis`), a leg's dG is the mean over repeats and its error
their standard deviation, with MBAR's own error beside it, as the all-atom
result reports a ligand edge.

Unlike a ligand network there is nothing to solve for: every edge joins a
variant to the wild type, so an edge's ddG is already that variant's, and no two
of them are compared through a third.  Measured values are per mutation, so they
are read from a CSV of ``name,ddG`` (kcal/mol) rather than from an SDF's fields.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .result import MIN_OVERLAP, _leg

#: the columns of the table and of edges.csv, in order
COLUMNS = ("edge", "mutations", "charge_change", "ddG", "error", "mbar_error",
           "dG_complex", "dG_solvent", "repeats", "min_overlap", "min_mixing",
           "complete", "forward_reverse", "exp_ddG", "signed_error")  # fmt: skip


def _experimental(path) -> dict[str, float]:
    """Measured ddG of binding by variant name (kcal/mol), from a CSV."""
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"{path} holds no rows")
    fields = {k.lower().strip(): k for k in rows[0]}
    name = next((fields[k] for k in ("name", "variant", "mutation") if k in fields), None)
    value = next((fields[k] for k in ("ddg", "ddg_kcal", "ddg_exp", "exp_ddg") if k in fields),
                 None)  # fmt: skip
    if name is None or value is None:
        raise ValueError(f"{path} needs a name column (name, variant or mutation) and a ddG "
                         f"one (ddG or exp_ddG); it has {', '.join(rows[0])}")  # fmt: skip
    out = {}
    for row in rows:
        try:
            out[str(row[name]).strip()] = float(row[value])
        except (TypeError, ValueError):
            continue
    return out


def results(workdir, log=print, experimental=None) -> dict:
    """Analyze every edge under ``workdir``; print one table and write edges.csv
    beside it (results_edges.csv).  ``experimental``: a CSV of measured ddG to
    compare with, by variant name."""
    work = Path(workdir)
    measured = _experimental(experimental) if experimental else {}
    rows = []
    for edge in sorted((work / "edges").iterdir()):
        if not edge.is_dir():
            continue
        legs = {name: _leg(edge / name) for name in ("complex", "solvent")
                if (edge / name).is_dir()}  # fmt: skip
        if len(legs) != 2 or any(v is None for v in legs.values()):
            rows.append({"edge": edge.name, "mutations": "", "repeats": 0})
            continue
        meta = legs["complex"]["meta"]
        comp, solv = legs["complex"], legs["solvent"]
        ddg = comp["dG"] - solv["dG"]
        sd = [x["sd"] for x in legs.values()]
        err = (float(np.sqrt(np.nansum(np.square(sd))))
               if not np.all(np.isnan(sd)) else float("nan"))  # fmt: skip
        name = meta["edge"][1]
        got = measured.get(name)
        rows.append(
            {
                "edge": edge.name,
                "mutations": ",".join(meta.get("mutations", ())),
                "charge_change": int(meta.get("charge_change") or 0),
                "ddG": ddg,
                "error": err,
                "mbar_error": float(np.sqrt(sum(x["mbar_error"] ** 2 for x in legs.values()))),
                "dG_complex": comp["dG"],
                "dG_solvent": solv["dG"],
                "repeats": min(x["repeats"] for x in legs.values()),
                "min_overlap": min(x["overlap"] for x in legs.values()),
                "min_mixing": min(x["mixing"] for x in legs.values()),
                "complete": min(x["complete"] for x in legs.values()),
                "forward_reverse": max(x["forward_reverse"] for x in legs.values()),
                "exp_ddG": got,
                "signed_error": None if got is None else ddg - got,
            }
        )
    _table(rows, log)
    path = work / "results_edges.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for row in rows:
            w.writerow(["" if row.get(c) is None else row.get(c, "") for c in COLUMNS])
    log(f"\n{path}")
    out = {"edges": rows}
    (work / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n",
                                       encoding="utf-8")  # fmt: skip
    return out


def _table(rows, log) -> None:
    """One table, every column, and the statistics against measurement under it."""
    head = (f"{'edge':<22} {'mutations':<24} {'dq':>3} {'ddG':>8} {'+-':>6} {'mbar':>6} "
            f"{'cplx':>9} {'solv':>9} {'rep':>4} {'ovl':>6} {'mix':>6} {'done':>5} "
            f"{'f-r':>6} {'exp':>7} {'err':>7}")  # fmt: skip
    log(head)
    log("-" * len(head))
    for r in rows:
        if not r.get("repeats"):
            log(f"{r['edge']:<22} {'not run':<24}")
            continue
        flag = " *" if r["min_overlap"] < MIN_OVERLAP else ""
        exp = "" if r["exp_ddG"] is None else f"{r['exp_ddG']:7.2f}"
        err = "" if r["signed_error"] is None else f"{r['signed_error']:+7.2f}"
        log(f"{r['edge']:<22} {r['mutations']:<24} {r['charge_change']:3d} "
            f"{r['ddG']:8.2f} {r['error']:6.2f} "
            f"{r['mbar_error']:6.2f} {r['dG_complex']:9.2f} {r['dG_solvent']:9.2f} "
            f"{r['repeats']:4d} {r['min_overlap']:6.3f} {r['min_mixing']:6.3f} "
            f"{r['complete']:5.0%} {r['forward_reverse']:6.2f} "
            f"{exp:>7} {err:>7}{flag}")  # fmt: skip
    if any(r.get("charge_change") for r in rows):
        log("  an edge whose dq is not zero balanced the charge with an ion, so its ddG "
            "carries the finite-size error of that ion's own free energy, which cancels "
            "between the two legs only as far as the two boxes are alike")  # fmt: skip
    if any(r.get("min_overlap", 1) < MIN_OVERLAP for r in rows):
        log(f"  * neighbouring windows share less than {MIN_OVERLAP} of their samples, so "
            "MBAR has little to join them by: more windows, or longer")  # fmt: skip
    pairs = [(r["ddG"], r["exp_ddG"]) for r in rows if r.get("exp_ddG") is not None]
    if len(pairs) >= 2:
        got = np.array([p[0] for p in pairs], float)
        want = np.array([p[1] for p in pairs], float)
        mue = float(np.mean(np.abs(got - want)))
        rmse = float(np.sqrt(np.mean((got - want) ** 2)))
        r = float(np.corrcoef(got, want)[0, 1]) if len(pairs) > 2 else float("nan")
        log(f"\nagainst measurement, over {len(pairs)} mutations: MUE {mue:.2f}, "
            f"RMSE {rmse:.2f} kcal/mol, R {r:.2f}")  # fmt: skip
