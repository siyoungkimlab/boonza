"""The ``boonza`` command line.

    boonza info system.dms
    boonza convert system.mae system.dms [-s "protein or resname LIG"]
    boonza select system.dms "within 5 of resname LIG"
    boonza validate system.dms [--strict]
    boonza knots system.dms [--max-cycle 10] [--ignore-excluded]
    boonza diff a.dms b.dms [--rtol 1e-6] [--no-positions]
    boonza describe system.dms "resname LIG and name C1" [--terms all] [--pairs]
    boonza dssp protein.pdb [--simplified]
    boonza kinase kinase.pdb [more.mae ...] [--chain A] [--json]   (DFG state and cluster)
    boonza rmsd docked.pdb crystal.pdb [--ligand SEL] [--align order|sequence|none]
    boonza rmsd system.pdb crystal.pdb --traj md.xtc     (one RMSD per frame)
    boonza drmsd system.pdb --traj md.xtc [--reference crystal.pdb] [--cutoff 5]
    boonza poses system.dms --traj md.dcd [--cutoff 1.5] [-o poses/]   (representative frames)
    boonza sites system.dms --traj a.dcd b.dcd [-o sites/]   (where a ligand goes, pooled)
    boonza pockets traj --workdir run/md --model martini3 -o pockets/   (fpocket, every frame)
    boonza cavity traj --workdir run/md --model martini3 -o cavity/   (SiteMap-style sites)
    boonza build --smiles 'CC(=O)Oc1ccccc1C(=O)O' -o aspirin.sdf
    boonza summarize complex.pdb [--focus 'resname LIG'] [--json]
    boonza build --sequence ACDEFGHIK --conformation helix -o peptide.pdb
    boonza parameterize in.dms out.dms -f aa.charmm.c36m -f water.tip3p_charmm

``validate``, ``knots`` and ``diff`` exit with status 1 when they find
something.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

#: what the site and pose commands align runs on, unless told otherwise
DEFAULT_ALIGN = "protein and name CA"


def _load(path, structure_only=False):
    import boonza

    if structure_only and str(path).lower().endswith((".dms", ".dms.gz", ".dms.bz2")):
        return boonza.load(path, structure_only=True)
    return boonza.load(path)


def _info(args) -> int:
    from .trajectory import is_trajectory

    if is_trajectory(args.file):
        return _trajectory_info(args.file)
    s = _load(args.file)
    print(f"{args.file}: {s.natoms} atoms, {s.nbonds} bonds, {s.nresidues} residues, "
          f"{s.nchains} chains, {s.ncts} cts, {s.nfragments} molecules")  # fmt: skip
    if s.cell.any():
        print("cell:", " ".join(f"[{' '.join(f'{x:g}' for x in row)}]" for row in s.cell))
    if s.atoms.props:
        print("extra atom columns:", ", ".join(s.atoms.props))
    info = s.nonbonded_info
    if info.vdw_funct:
        print(f"nonbonded: {info.vdw_funct} {info.vdw_rule}".rstrip())
    if s.tables:
        width = max(map(len, s.tables))
        for name in sorted(s.tables):
            t = s.tables[name]
            extra = f", {len(t.overrides)} overrides" if len(t.overrides) else ""
            print(f"  {name:<{width}}  {t.category:<10} {len(t):>9} terms "
                  f"{len(t.params):>7} params{extra}")  # fmt: skip
    if s.aux_tables:
        print("aux tables:", ", ".join(sorted(s.aux_tables)))
    return 0


def _trajectory_info(path) -> int:
    """What a trajectory holds: its frames, their atoms, the time they cover and
    the box they were under.

    Only the first and last frames are read, so this costs the same on a
    gigabyte as on a megabyte.
    """
    from pathlib import Path

    from .trajectory import open_trajectory

    traj = open_trajectory(path)
    size = Path(path).stat().st_size
    print(f"{path}: {traj.format}, {len(traj)} frames of {traj.natoms} atoms, "
          f"{size / 1e6:,.1f} MB")  # fmt: skip
    if not len(traj):
        return 0
    first, last = traj[0], traj[len(traj) - 1]
    if first.time is not None and last.time is not None:
        span = f"{first.time:g} to {last.time:g} ps"
        gap = (last.time - first.time) / max(len(traj) - 1, 1)
        every = f", {gap / 1000:g} ns apart" if len(traj) > 1 else ""
        steps = (f" (steps {first.step:,} to {last.step:,})"
                 if first.step is not None and last.step is not None else "")  # fmt: skip
        print(f"time: {span}{every}{steps}")
    for label, frame in (("first", first), ("last", last)):
        if frame.box is None or not np.any(frame.box):
            print(f"{label} frame: no box")
            continue
        box = np.asarray(frame.box, float)
        edges = " x ".join(f"{x:.2f}" for x in np.diag(box))
        skew = "" if np.allclose(box, np.diag(np.diag(box))) else " (not orthorhombic)"
        print(f"{label} frame: box {edges} A{skew}, volume "
              f"{abs(float(np.linalg.det(box))) / 1000:,.1f} nm^3")  # fmt: skip
        if len(traj) == 1:
            break
    return 0


def _convert(args) -> int:
    import boonza

    s = _load(args.input, args.structure_only)
    if args.selection:
        s = s.clone(s.select(args.selection).ids)
    boonza.save(s, args.output)
    print(f"wrote {s.natoms} atoms to {args.output}")
    return 0


def _solute(args) -> int:
    """A copy of a run without the water and the salt it swam in."""
    from pathlib import Path

    from .solute import BESIDE, VIEW, solute_ids, solvent_selection, write_solute

    runs = []
    for d in args.workdir or []:
        here = Path(d)
        want = (*BESIDE, VIEW)
        runs.append((here / "solvated.dms", here / "trajectory.dcd",
                     [here / n for n in want] + [here.parent / n for n in want]))  # fmt: skip
    if args.system:
        if not args.traj:
            raise ValueError("give SYSTEM with --traj, or --workdir for runs of their own")
        for traj in args.traj:
            runs.append((Path(args.system), Path(traj), []))
    if not runs:
        raise ValueError("give SYSTEM with --traj, or --workdir")
    out = Path(args.out)
    for k, (structure, traj, beside) in enumerate(runs):
        s = _load(structure)
        where = out if len(runs) == 1 else out / f"run_{k}"
        if args.dry_run:
            ids = solute_ids(s, args.keep)
            print(
                f"{structure}: {len(ids)} of {s.natoms} atoms kept"
                f" ({100 * len(ids) / max(s.natoms, 1):.0f}%)"
                f"; dropping {solvent_selection(s) if not args.keep else args.keep!r}"
            )
            continue
        got = write_solute(s, traj, where, args.keep, beside)
        print(
            f"{got['out']}: {got['atoms']} of {got['of']} atoms"
            f" ({100 * got['atoms'] / max(got['of'], 1):.0f}%), {got['frames']} frames"
        )
    if not args.dry_run and len(runs) == 1:
        print(f"read it as the run itself: boonza sites --workdir {out}")
    return 0


def _select(args) -> int:
    ids = _load(args.file).select(args.selection).ids
    print(" ".join(map(str, ids.tolist())))
    return 0


def _validate(args) -> int:
    from .validate import validate

    problems = validate(_load(args.file), strict=args.strict, max_ring=args.max_ring)
    for p in problems:
        print(p)
    if not problems:
        print("no problems found")
    return int(bool(problems))


def _knots(args) -> int:
    from .validate import find_knots

    s = _load(args.file, structure_only=not args.ignore_excluded)
    knots = find_knots(s, args.max_cycle, args.selection, args.ignore_excluded)
    for ring, bond, _ in knots:
        print(f"bond {bond[0]}-{bond[1]} passes through ring {' '.join(map(str, ring))}")
    print(f"{len(knots)} knots")
    return int(bool(knots))


def _diff(args) -> int:
    from .diff import diff

    found = diff(
        _load(args.a),
        _load(args.b),
        rtol=args.rtol,
        positions=not args.no_positions,
        canonical=args.canonical,
    )
    for d in found:
        print(d)
    if not found:
        print("no differences")
    return int(bool(found))


def _describe(args) -> int:
    from .describe import describe

    report = describe(_load(args.file), args.selection, terms=args.terms, pairs=args.pairs or None)
    print(report)
    return 0


def _dssp(args) -> int:
    from .secondary import dssp

    s = _load(args.file)
    codes = np.asarray(dssp(s, simplified=args.simplified))[0]
    chains = s.residues["chain"]
    for c in np.unique(chains).tolist():
        line = "".join(x if len(x) == 1 else "-" for x in codes[chains == c].tolist())
        if line.strip("-"):
            print(f"{s.chains['name'][c] or '_'}: {line}")
    return 0


def _phipsi(args) -> int:
    from .secondary import backbone_dihedrals

    s = _load(args.file)
    phi, psi, omega = (a[0] for a in backbone_dihedrals(s))
    res = s.residues
    chains = s.chains["name"][res["chain"]]
    print(f"{'chain':>5} {'resid':>6} {'res':>4} {'phi':>8} {'psi':>8} {'omega':>8}")
    for i in np.flatnonzero(~(np.isnan(phi) & np.isnan(psi))).tolist():
        vals = " ".join(
            "       -" if np.isnan(v) else f"{v:8.2f}" for v in (phi[i], psi[i], omega[i])
        )
        print(f"{chains[i] or '_':>5} {res['resid'][i]:>6} {res['name'][i]:>4} {vals}")
    return 0


def _kinase(args) -> int:
    import dataclasses
    import json

    from .kinase import kinase_states

    rows = []
    for path in args.files:
        found = kinase_states(_load(path), chain=args.chain, lys=args.lys, glu=args.glu,
                              dfg=args.dfg)  # fmt: skip
        if not found:
            print(f"{path}: no kinase domain found", file=sys.stderr)
        rows += [(path, st) for st in found]
    if args.json:
        clean = lambda v: None if isinstance(v, float) and np.isnan(v) else v  # noqa: E731
        out = []
        for path, st in rows:
            d = {k: [clean(x) for x in v] if isinstance(v, tuple) else clean(v)
                 for k, v in dataclasses.asdict(st).items()}  # fmt: skip
            out.append({"file": str(path), **d, "label": st.label, "active": st.active,
                        "spine": st.spine, "loop": st.loop})  # fmt: skip
        print(json.dumps(out, indent=1))
        return 0 if rows else 1
    num = lambda v, fmt: "-" if np.isnan(v) else format(v, fmt)  # noqa: E731
    width = max([len(os.path.basename(str(p))) for p, _ in rows] + [4])
    print(f"{'file':<{width}} {'chain':>5} {'state':<16} {'dist':>5} {'C-helix':>7} {'loop':>8} "
          f"{'D1':>5} {'D2':>5} {'Lys':>5} {'Glu':>5} {'DFG':>5}  notes")  # fmt: skip
    for path, st in rows:
        print(f"{os.path.basename(str(path)):<{width}} {st.chain or '_':>5} {st.label:<16} "
              f"{num(st.cluster_distance, '.2f'):>5} {st.chelix or '-':>7} {st.loop or '-':>8} "
              f"{num(st.d1, '.1f'):>5} {num(st.d2, '.1f'):>5} {st.lys:>5} {st.glu:>5} {st.dfg:>5}  "
              f"{'; '.join(st.notes)}".rstrip())  # fmt: skip
    return 0 if rows else 1


def _rmsd(args) -> int:
    from .symmetry import ligand_rmsd
    from .trajectory import open_trajectory

    mobile = _load(args.mobile)
    traj = open_trajectory(args.traj, mobile) if args.traj else None
    align = None if args.align == "none" else args.align
    r = ligand_rmsd(mobile, _load(args.reference), ligand=args.ligandsel,
                    reference_ligand=args.ref_ligandsel, fit=args.mobsel,
                    reference_fit=args.refsel, align=align, positions=traj)  # fmt: skip
    if traj is None:
        print(f"protein fit RMSD ({args.align}): {r.fit_rmsd:.3f} A")
        if r.plain_rmsd is not None:
            print(f"ligand RMSD, atoms in order: {r.plain_rmsd:.3f} A")
        print(f"ligand RMSD, symmetry-corrected: {r.rmsd:.3f} A "
              f"({len(r.reference_ligand)} heavy atoms)")  # fmt: skip
        return 0
    print(f"{'frame':>6} {'fit':>8} {'ligand':>8} {'in order':>9}")
    for k in range(len(r.rmsd)):
        plain = "-" if r.plain_rmsd is None else f"{r.plain_rmsd[k]:.3f}"
        print(f"{k:6d} {r.fit_rmsd[k]:8.3f} {r.rmsd[k]:8.3f} {plain:>9}")
    within = float((r.rmsd < 2.0).mean())
    print(f"ligand RMSD (symmetry-corrected) mean {r.rmsd.mean():.3f}, min {r.rmsd.min():.3f}, "
          f"max {r.rmsd.max():.3f} A; {within:.0%} of frames under 2 A")  # fmt: skip
    return 0


def _drmsd(args) -> int:
    from .symmetry import drmsd
    from .trajectory import open_trajectory

    system = _load(args.system)
    traj = open_trajectory(args.traj, system) if args.traj else None
    reference = _load(args.reference) if args.reference else None
    r = drmsd(system, reference, ligand=args.ligandsel, protein=args.proteinsel,
              cutoff=args.cutoff, positions=traj, reference_ligand=args.ref_ligandsel,
              symmetry=not args.no_symmetry, periodic=not args.no_pbc)  # fmt: skip
    print(f"pocket: {len(r.pocket)} atoms within {args.cutoff:g} A of "
          f"{len(r.reference_ligand)} ligand atoms")  # fmt: skip
    if traj is None:
        print(f"dRMSD, symmetry-corrected: {r.drmsd:.3f} A")
        if r.plain_drmsd is not None:
            print(f"dRMSD, atoms in order: {r.plain_drmsd:.3f} A")
        return 0
    print(f"{'frame':>6} {'dRMSD':>8} {'in order':>9}")
    for k in range(len(r.drmsd)):
        plain = "-" if r.plain_drmsd is None else f"{r.plain_drmsd[k]:.3f}"
        print(f"{k:6d} {r.drmsd[k]:8.3f} {plain:>9}")
    print(f"dRMSD mean {r.drmsd.mean():.3f}, min {r.drmsd.min():.3f}, "
          f"max {r.drmsd.max():.3f} A")  # fmt: skip
    return 0


def _separate_sites(system, prot, share, cutoff: float = 8.0) -> int:
    """How many spatially separate patches the contacted atoms fall into."""
    from .graph import connected_components

    touched = prot[share > 0.1]
    if len(touched) < 2:
        return len(touched)
    xyz = system.positions[touched]
    d = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1))
    i, j = np.nonzero(np.triu(d <= cutoff, 1))
    _, groups = connected_components(len(touched), i, j)
    return groups


def _reference_frame(system, traj, args):
    """``(a typical bound frame, protein atoms touched per frame)``, in one pass.

    The first frame may have the ligand elsewhere -- out in bulk, or not yet
    settled -- and the *most* contacting frame is an outlier by construction,
    so neither should decide what the pocket is.
    """
    from .poses import bound_frame, pocket_contacts

    counts, share = pocket_contacts(system, traj, ligand=args.ligandsel,
                                    protein=args.proteinsel, cutoff=args.pocket_cutoff,
                                    periodic=not args.no_pbc)  # fmt: skip
    bound = int((counts > 0).sum())
    print(f"the ligand touches {args.proteinsel!r} in {bound} of {len(counts)} frames "
          f"({100 * bound / len(counts):.0f}%)")  # fmt: skip
    best = bound_frame(counts)
    print(f"pocket taken from frame {best}, a median one of those ({counts[best]} atoms within "
          f"{args.pocket_cutoff:g} A)")  # fmt: skip
    patches = _separate_sites(system, system.select(args.proteinsel).ids, share)
    if patches > 1:
        print(f"Warning: the ligand visits {patches} separate patches of the protein. This "
              "groups poses against one of them; use 'boonza sites' to separate them first, "
              "or --pocketsel to say which.")  # fmt: skip
    # the counts settle the run too, from this one pass
    return _frame_system(system, traj[best]), counts


def _frame_system(system, frame):
    """``system`` at one frame, in that frame's own box.

    A trajectory gives a Frame (positions and box), an array of structures
    gives coordinates only. Under NPT the box drifts from the system's cell, and
    minimum images taken in the wrong box put atoms across the cell from where
    they are.
    """
    out = system.clone()
    out.positions = getattr(frame, "positions", frame)
    box = getattr(frame, "box", None)
    if box is not None and np.any(box):
        out.cell = box
    return out


def _structures(paths, log=print):
    """Frames from separate structure files: heavy atoms, matched by name.

    Docking and structure prediction hand back a folder rather than a
    trajectory, and those files rarely agree on how many hydrogens they carry
    or what order the atoms come in -- so the heavy atoms of each are put in
    the order of the first, by chain, residue and atom name.
    """
    from pathlib import Path

    import boonza

    def named(system, ids):
        chains, residues = system.chains["name"], system.residues
        of_residue = system.atoms["residue"]
        return [
            (str(chains[residues["chain"][r]]), int(residues["resid"][r]), str(n))
            for r, n in zip(of_residue[ids], system.atoms["name"][ids], strict=True)
        ]

    first = boonza.load(str(paths[0]))
    keep = first.select("noh").ids
    system = first.clone(keep)
    order = {k: i for i, k in enumerate(named(first, keep))}
    if len(order) != len(keep):
        raise ValueError(f"{paths[0]} names two atoms of a residue the same: they cannot be paired")
    frames, kept = [], []
    for path in paths:
        one = boonza.load(str(path))
        heavy = one.select("noh").ids
        here = named(one, heavy)
        if set(here) != set(order):
            log(f"  {Path(path).name} holds different atoms: left out")
            continue
        at = np.empty(len(order), np.int64)
        for i, key in enumerate(here):
            at[order[key]] = heavy[i]
        frames.append(one.positions[at])
        kept.append(str(path))
    if len(frames) < 2:
        raise ValueError(f"{len(frames)} of {len(paths)} structures could be compared")
    return system, np.array(frames), kept


def _poses(args) -> int:
    import json
    import shutil
    from pathlib import Path

    import boonza

    if not args.structures and not (args.system and args.traj):
        raise ValueError("give SYSTEM with --traj, or --structures for separate files")

    from .analysis import settled
    from .poses import pocket_contacts
    from .trajectory import open_trajectory

    if args.structures:  # a folder of structures rather than a trajectory
        system, traj, files = _structures(args.structures)
        print(f"comparing {len(traj)} of {len(args.structures)} structures")
        args.no_settle = True  # they are not a time series: there is no drift to drop
    else:
        system, files = _load(args.system), None
        traj = open_trajectory(args.traj, system)
    # probes.json sits beside the run (or a directory up, as swim writes it), and
    # names the probes the pocket must not be built from
    beside = [Path(args.system).parent] if getattr(args, "system", None) else []
    _cg_poses_selections(args, system, beside)
    counts = None
    if args.reference:
        reference = _load(args.reference)
    else:
        reference, counts = _reference_frame(system, traj, args)
    kept = np.arange(len(traj))
    if not args.no_settle:
        if counts is None:  # a reference was given, so nothing has counted yet
            counts, _ = pocket_contacts(system, traj, ligand=args.ligandsel,
                                        protein=args.proteinsel, cutoff=args.pocket_cutoff,
                                        periodic=not args.no_pbc)  # fmt: skip
        start = settled(counts.astype(float))
        # settling may only drop an approach, never a state. A series is not stationary
        # while the ligand arrives, and it is not stationary when the ligand moves from
        # one place to another either; what tells them apart is that during an approach
        # the ligand is not yet touching much.
        if start and np.median(counts[:start]) < 0.5 * np.median(counts[start:]):
            print(f"arrived by frame {start} of {len(traj)}: the {start} frames before it "
                  "touch little of the protein and are left out")  # fmt: skip
            kept = kept[start:]
        elif start:
            print(
                f"not settling: the {start} frames before frame {start} touch as much "
                "protein as the rest, so they are another state and not an approach"
            )
    kept = kept[:: args.stride]
    if len(kept) < 2:
        raise ValueError(f"{len(kept)} frames left to group: lower --stride")
    p = boonza.poses(system, traj[kept[0] : kept[-1] + 1 : args.stride], reference,
                     cutoff=args.cutoff,
                     min_population=args.min_population, ligand=args.ligandsel,
                     protein=args.proteinsel, pocket_cutoff=args.pocket_cutoff,
                     pocket=args.pocketsel,
                     symmetry=not args.no_symmetry, periodic=not args.no_pbc)  # fmt: skip
    what = "structures" if files else "frames"
    print(f"{len(p)} poses of {len(kept)} {what}, cut at {args.cutoff:g} A dRMSD")
    head = "representative" if files else "frame"
    print(f"{'pose':>4} {head:>14} {'share':>7} {'spread':>7} {what:>10}")
    for k, pose in enumerate(p):
        centre = Path(files[kept[pose.center]]).name if files else str(kept[pose.center])
        print(f"{k:4d} {centre:>14} {100 * pose.population:6.1f}% "
              f"{pose.spread:6.2f} A {len(pose):10d}")  # fmt: skip
    cutoffs, share, count = p.sweep()
    print("\ncutoff (A) " + " ".join(f"{c:5.2f}" for c in cutoffs))
    print("largest    " + " ".join(f"{100 * s:4.0f}%" for s in share))
    print("poses      " + " ".join(f"{c:5d}" for c in count))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        glue = None
        if not files and not args.no_pbc:  # trajectories are wrapped: put the complex back together
            from .glue import Glue

            glue = Glue(system, glue=f"({args.proteinsel}) or ({args.ligandsel})",
                        center=args.proteinsel)  # fmt: skip
        doc = {"frames": len(kept), "cutoff": args.cutoff, "pocket_cutoff": args.pocket_cutoff,
               "ligand": args.ligandsel, "stride": args.stride, "poses": []}  # fmt: skip
        for k, pose in enumerate(p):
            frame = int(kept[pose.center])
            if files:  # the representative is one of the files: copy it, hydrogens and all
                source = Path(files[frame])
                name = f"pose_{k:03d}_{source.name}"
                shutil.copy2(source, out / name)
            else:
                written = _frame_system(system, traj[frame])
                if glue is not None and written.cell.any():
                    written.positions, written.cell = glue(written.positions, written.cell)
                name = f"pose_{k:03d}.{args.format}"
                boonza.save(written, out / name)
            record = {"file": name, "population": pose.population, "spread": pose.spread,
                      "frames": len(pose)}  # fmt: skip
            if files:  # say which structures, not which frame numbers
                record["representative"] = files[frame]
                record["members"] = [files[int(i)] for i in kept[pose.frames]]
            else:
                record["frame"] = frame
                record["members"] = kept[pose.frames].tolist()
            doc["poses"].append(record)
        doc["sweep"] = {"cutoff": cutoffs.tolist(), "largest": share.tolist(),
                        "poses": count.tolist()}  # fmt: skip
        (out / "poses.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {len(p)} structures and poses.json to {out}")
    return 0


def _cg_poses_selections(args, system, workdirs=()) -> None:
    """A coarse-grained pocket is made of backbone beads, and its probes have to
    be named: the default ligand selection would take the protein itself."""
    from .symmetry import DEFAULT_FIT, DEFAULT_LIGAND

    if not _coarse_grained(system):
        return
    if getattr(args, "proteinsel", None) in (None, DEFAULT_ALIGN, DEFAULT_FIT):
        args.proteinsel = _backbone_selection(system, _probes_of(workdirs))
        print(f"the pocket is made of {args.proteinsel!r} "
              "(a coarse-grained system has no CA atoms)")  # fmt: skip
    if getattr(args, "ligandsel", None) in (None, DEFAULT_LIGAND):
        raise ValueError("say which probe to pose with --ligand, e.g. \"resname EK\": in a "
                         "coarse-grained system the default ligand selection would take the "
                         "protein itself.  'boonza probes' maps every probe at once")  # fmt: skip


def _probes_of(workdirs) -> list[str]:
    """The probe residue names of coarse-grained swim runs, from their probes.json."""
    import json
    from pathlib import Path

    out: list[str] = []
    for d in workdirs or []:
        for candidate in (Path(d) / "probes.json", Path(d).parent / "probes.json"):
            if candidate.is_file():
                out += json.loads(candidate.read_text(encoding="utf-8"))["probes"]
                break
    return list(dict.fromkeys(out))


def _backbone_selection(system, without=()) -> str:
    """The beads a coarse-grained backbone is made of, of those this system has:
    BB under Martini, GN, GC and GO under SIRAH.

    ``without`` are residue names to leave out -- the probes of a swim, which
    carry backbone beads of their own.  A fit on every BB bead in the box is a
    fit on 420 diffusing probes and 85 of protein, which puts every frame in a
    different frame of reference and leaves a parked probe looking like bulk.
    """
    from .md.monitor import CG_BACKBONE

    here = [n for n in CG_BACKBONE if len(system.select(f"name {n}").ids)]
    beads = "name " + " ".join(here or CG_BACKBONE)
    return f"({beads}) and not resname {' '.join(without)}" if without else beads


def _coarse_grained(system) -> bool:
    """A coarse-grained system: backbone beads rather than alpha carbons (BB
    under Martini, GN, GC and GO under SIRAH)."""
    from .md.monitor import CG_BACKBONE

    if len(system.select("protein and name CA").ids):
        return False
    return len(system.select("name " + " ".join(CG_BACKBONE)).ids) >= 3


def _swim_selections(args, system) -> None:
    """Fill in what an all-atom `boonza swim` run needs, when the defaults would miss
    it: its ligands are chain LIG, and a probe of the peptide libraries is capped
    amino acids, ACE-X-NME, which the default ligand selection takes for protein
    and the default fit for alpha carbons to align on.  Fragments, which the
    defaults read right, are left to them."""
    from .md.swim import LIGAND_CHAIN
    from .symmetry import DEFAULT_LIGAND

    if not len(system.select(f"chain {LIGAND_CHAIN}").ids):
        return
    if getattr(args, "ligandsel", None) in (None, DEFAULT_LIGAND):
        theirs = set(system.select(f"chain {LIGAND_CHAIN} and noh").ids.tolist())
        if not theirs <= set(system.select(DEFAULT_LIGAND).ids.tolist()):
            args.ligandsel = f"chain {LIGAND_CHAIN} and noh"
            print(f"the ligands of the swim: {args.ligandsel!r} (its peptide probes are "
                  "residues the default ligand selection takes for protein)")  # fmt: skip
    if getattr(args, "alignsel", None) in (None, DEFAULT_ALIGN):
        if len(system.select(f"({DEFAULT_ALIGN}) and chain {LIGAND_CHAIN}").ids):
            args.alignsel = f"({DEFAULT_ALIGN}) and not chain {LIGAND_CHAIN}"
            print(f"aligning on {args.alignsel!r} (a fit on the probes' alpha carbons "
                  "too is a fit on what moves)")  # fmt: skip


def _cg_selections(args, system, workdirs) -> None:
    """Fill in what a coarse-grained run needs: the probes of a coarse-grained
    `boonza swim` simulation, and its backbone beads to align on.  An all-atom
    run is :func:`_swim_selections`'."""
    from .symmetry import DEFAULT_LIGAND

    if not _coarse_grained(system):
        _swim_selections(args, system)
        return
    probes = _probes_of(workdirs)
    if getattr(args, "alignsel", None) in (None, DEFAULT_ALIGN):
        args.alignsel = _backbone_selection(system, probes)
        why = ", and a fit on the probes too is a fit on what moves" if probes else ""
        print(f"aligning on {args.alignsel!r} (a coarse-grained system has no CA atoms{why})")
    if getattr(args, "ligandsel", None) in (None, DEFAULT_LIGAND) and probes:
        # A probe is named after its sequence, and a one-residue probe of a
        # tryptophan is called W -- which is what Martini calls its water.  Asked
        # for the probes by name alone, a run of the single-residue library hands
        # back every water bead in the box as a ligand, and then nothing is a
        # site because the whole box is.  The probes of a swim are a chain of
        # their own, so name that too; a run from before they were given one has
        # the solvent named out instead.
        import re

        from .md.cgswim import PROBE_CHAIN
        from .probemap import SOLVENT_NAMES

        names = "resname " + " ".join(probes)
        theirs = sorted(c for c in {str(x).strip() for x in system.chains["name"]}
                        if re.fullmatch(PROBE_CHAIN + r"\d*", c))  # fmt: skip
        if theirs:
            args.ligandsel = f"({names}) and chain {' '.join(theirs)}"
        else:
            args.ligandsel = f"({names}) and not resname {' '.join(SOLVENT_NAMES)}"
        print(f"the probes of the run(s): {args.ligandsel}")


TRIAGE_FIELDS = ["run", "outcome", "frames", "from_start", "drifted", "from_start_max",
                 "from_input", "drifted_input", "input_move",
                 "from_end", "from_pose", "pose_frame", "population", "n_poses",
                 "late_population", "late_from_pose", "moved", "polar_contacts",
                 "apolar_contacts", "ionic_contacts", "contact_residues",
                 "settled", "note"]  # fmt: skip


def _triage(args) -> int:
    """Measure many runs of one system, for picking the few worth opening."""
    import csv
    import json
    from pathlib import Path

    import boonza

    from .trajectory import open_trajectory
    from .triage import frame_system, triage

    out = Path(args.out)
    (out / "structures").mkdir(parents=True, exist_ok=True)
    # boonza modes reads the ligand back from here, so its session shows the same one
    chosen = {"ligandsel": args.ligandsel, "proteinsel": args.proteinsel,
              "pocketsel": args.pocketsel}  # fmt: skip
    (out / "triage.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    rows, prints = [], {}
    for d in args.workdir:
        here = Path(d)
        row = {"run": here.name}
        status = here / "status.json"
        if status.exists():
            row["outcome"] = json.loads(status.read_text(encoding="utf-8")).get("outcome", "")
        if row.get("outcome") == "detached" and not args.keep_detached:
            # the ligand left and the run stopped saying so: nothing to measure
            rows.append({**row, "note": "detached"})
            print(f"{here.name}: detached", flush=True)
            continue
        if not (here / "trajectory.dcd").exists():
            rows.append({**row, "note": "no trajectory"})
            continue
        try:
            system = _load(here / "solvated.dms")
            traj = open_trajectory(here / "trajectory.dcd", system)
            # the pose as prepped, when the workdir kept it: measured against as
            # well, so a run that left during equilibration is not read as stable.
            # boonza md copies its input in as `input` plus the original's
            # suffixes, so the name varies with what was handed to it
            # (input.prepped.mae, input.mae); final.toml names it outright.
            ref = None
            for f in sorted(here.glob("input*.mae")) + sorted(here.glob("input*.mae.gz")):
                try:
                    ref = _load(f)
                    break
                except Exception:  # not readable: measure the rest of the run anyway
                    continue
            got = triage(system, traj, reference=ref, ligand=args.ligandsel,
                         protein=args.proteinsel, pocket=args.pocketsel,
                         cutoff=args.pose_cutoff,
                         fingerprint=not args.no_fingerprint)  # fmt: skip
        except Exception as e:  # one unreadable run must not stop the other thousand
            rows.append({**row, "note": f"{type(e).__name__}: {e}"[:90]})
            print(f"{here.name}: {type(e).__name__}: {e}"[:100], flush=True)
            continue
        row.update({k: getattr(got, k) for k in TRIAGE_FIELDS if hasattr(got, k)})
        row["settled"] = int(got.settled)
        rows.append({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
        if got.fingerprint is not None:
            prints[here.name] = got.fingerprint
        glue = None
        for what, k in (("pose", got.pose_frame), ("initial", 0), ("last", len(traj) - 1)):
            if what != "pose" and not args.all_frames:
                continue
            s = frame_system(system, traj, k, glue)
            keep = s.select("not (water or ions)").ids  # a viewer wants no box of water
            boonza.save(s.clone(keep),
                        out / "structures" / f"{here.name}_{what}.{args.format}")  # fmt: skip
        print(f"{here.name}: drifted {got.drifted:.2f} A, pose holds "
              f"{100 * got.population:.0f}% of the run"
              f"{', settled late' if got.settled else ''}{'  ' + got.note if got.note else ''}",
              flush=True)  # fmt: skip
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, TRIAGE_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if prints:
        np.savez(out / "fingerprints.npz", **prints)
    done = [r for r in rows if r.get("frames")]
    print(f"\n{len(rows)} run(s), {len(done)} measured, {len(prints)} fingerprinted "
          f"-> {out / 'summary.csv'}")  # fmt: skip
    print(f"{sum(1 for r in done if r.get('settled'))} left where they started and settled")
    return 0


GBSA_FIELDS = ["run", "outcome", "frames", "model", "dg", "sem", "std", "best", "best_frame",
               "late", "vdw", "elec", "gb", "sa", "bonded", "note"]  # fmt: skip


def _gbsa(args) -> int:
    """MM/GBSA binding energy of the ligand in each run, frame by frame."""
    import csv
    import json
    from pathlib import Path

    from .gbsa import TERMS, gbsa
    from .trajectory import open_trajectory

    if args.traj and (len(args.path) != 1 or Path(args.path[0]).is_dir()):
        raise ValueError("--traj goes with one structure file; a run directory has its own")
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for p in args.path:
        here = Path(p)
        if here.is_dir():  # resolved: "." has no name of its own
            name = here.resolve().name
            structure, traj = here / "solvated.dms", here / "trajectory.dcd"
            if not traj.exists():
                traj = None
        else:
            name, structure, traj = here.stem, here, Path(args.traj) if args.traj else None
        row = {"run": name, "model": args.model}
        status = here / "status.json"
        if status.is_file():
            row["outcome"] = json.loads(status.read_text(encoding="utf-8")).get("outcome", "")
        if row.get("outcome") == "detached" and not args.keep_detached:
            # the ligand left and the run stopped saying so: nothing to score
            rows.append({**row, "note": "detached"})
            print(f"{name}: detached", flush=True)
            continue
        try:
            system = _load(structure)
            positions = open_trajectory(traj, system) if traj else None
            got = gbsa(system, positions, ligand=args.ligandsel, receptor=args.receptorsel,
                       keep=args.keep, model=args.model, salt=args.salt, stride=args.stride,
                       platform=args.platform)  # fmt: skip
        except Exception as e:  # one unreadable run must not stop the other thousand
            rows.append({**row, "note": f"{type(e).__name__}: {e}"[:90]})
            print(f"{name}: {type(e).__name__}: {e}"[:100], flush=True)
            continue
        got_summary = got.summary()
        row.update({k: round(v, 3) if isinstance(v, float) else v for k, v in got_summary.items()})
        rows.append(row)
        with open(out / "frames" / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "total", *TERMS, "bonded"])
            total = got.total
            for k in range(len(got)):
                w.writerow([int(got.frames[k]), f"{total[k]:.3f}",
                            *[f"{got.terms[t][k]:.3f}" for t in (*TERMS, "bonded")]])  # fmt: skip
        parts = ", ".join(f"{t} {got_summary[t]:.1f}" for t in TERMS)
        print(f"{name}: dG {got_summary['dg']:.1f} +/- {got_summary['sem']:.1f} kcal/mol over "
              f"{got_summary['frames']} frame(s) ({parts}); best {got_summary['best']:.1f} at "
              f"frame {got_summary['best_frame']}", flush=True)  # fmt: skip
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, GBSA_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    done = [r for r in rows if r.get("frames")]
    print(f"\n{len(rows)} run(s), {len(done)} scored with {args.model} -> {out / 'summary.csv'}")
    if len(done) > 1:
        best = min(done, key=lambda r: r["dg"])
        print(f"lowest mean dG: {best['run']} at {best['dg']:.1f} kcal/mol")
    return 0


def _modes(args) -> int:
    """Group the runs into binding modes, and open one of each rather than a thousand."""
    import csv
    import json
    import shutil
    from pathlib import Path

    from .triage import modes

    where = Path(args.triage)
    loaded = np.load(where / "fingerprints.npz")
    names = list(loaded.files)
    if not names:
        raise ValueError(f"{where / 'fingerprints.npz'} holds no fingerprints")
    found = modes([loaded[n] for n in names], cutoff=args.cutoff)
    summary = {}
    if (where / "summary.csv").exists():
        summary = {
            r["run"]: r for r in csv.DictReader(open(where / "summary.csv", encoding="utf-8"))
        }
    print(f"{len(names)} pose(s) -> {len(found)} mode(s) at cosine {args.cutoff:g}\n")
    print(f"{'mode':>4s} {'runs':>5s} {'share':>6s} {'widest':>7s}  medoid")
    rows = []
    for n, (members, medoid, spread) in enumerate(
        zip(found.members, found.medoids, found.spread, strict=True)
    ):
        wide = "   <- widest pair is large: the cutoff may have merged two modes"
        print(f"{n:4d} {len(members):5d} {100 * len(members) / len(names):5.0f}% "
              f"{spread:7.2f}  {names[medoid]}"
              f"{wide if spread > 2 * args.cutoff else ''}")  # fmt: skip
        for i in members:
            rows.append({"run": names[i], "mode": n, "mode_runs": len(members),
                         "mode_spread": round(spread, 3), "medoid": names[medoid],
                         "is_medoid": int(i == medoid),
                         **{k: v for k, v in summary.get(names[i], {}).items()
                            if k != "run"}})  # fmt: skip
        if n + 1 >= args.max_modes:
            print(f"     ... {len(found) - args.max_modes} smaller mode(s) not listed")
            break
    out = Path(args.out) if args.out else None
    if out is None:
        return 0
    (out / "structures").mkdir(parents=True, exist_ok=True)
    cols = ["run", "mode", "mode_runs", "mode_spread", "medoid", "is_medoid"]
    cols += [c for c in (next(iter(summary.values()), {}) or {}) if c not in (*cols, "run")]
    with open(out / "modes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["mode"], -r["is_medoid"], r["run"])))
    ligand = args.ligandsel
    if ligand is None and (where / "triage.json").exists():
        ligand = json.loads((where / "triage.json").read_text(encoding="utf-8")).get("ligandsel")
    ligand = ligand or "not (polymer or water or ions)"
    reference = _load(args.reference) if args.reference else None
    picked = []
    for n, medoid in enumerate(found.medoids[: args.max_modes]):
        src = where / "structures"
        for f in sorted(src.glob(f"{names[medoid]}_*")):
            shutil.copy2(f, out / "structures" / f"mode{n:02d}_n{len(found.members[n])}_{f.name}")
        picked.append((n, names[medoid], len(found.members[n])))
    poses = _align_medoids(out, picked, reference)
    _write_sessions(out, poses, ligand)
    # boonza view draws the same ligand
    (out / "modes.json").write_text(json.dumps({"ligandsel": ligand}, indent=1), encoding="utf-8")
    print(f"\n{len(picked)} medoid(s) -> {out / 'modes.csv'} and a session beside it")
    return 0


#: what boonza modes fits the medoids on: alpha carbons, or the backbone beads
#: of a coarse-grained protein (Martini BB, SIRAH GC)
MEDOID_FIT = "(protein and name CA) or name BB GC"


def _align_medoids(out, picked, reference=None) -> list:
    """Fit every structure written for a mode onto one frame, in place.

    The frame is ``reference`` when given -- so the modes of several ligands
    can be overlaid -- and otherwise the largest mode's pose.  Each run's MD
    box leaves its frames wherever the run put them, tens of A apart, so
    without this a viewer opens a scatter of proteins.  Returns the pose of
    each mode, as ``(path, system)``, biggest mode first.
    """
    from pathlib import Path

    import boonza

    poses = []
    for n, run, count in picked:
        for f in sorted(Path(out, "structures").glob(f"mode{n:02d}_n{count}_{run}_*")):
            s = _load(f)
            if reference is None:
                reference = s  # the largest mode's first file: the frame for the rest
            else:
                a, b = s.select(MEDOID_FIT).ids, reference.select(MEDOID_FIT).ids
                # the same system pairs in order; a reference from elsewhere
                # (a crystal structure, another ligand's run) by sequence
                boonza.superpose(s, reference, sel=MEDOID_FIT,
                                 match="order" if len(a) == len(b) else "sequence")  # fmt: skip
                boonza.save(s, f)
            if "_pose." in f.name:
                poses.append((f, s))
    return poses


#: modes shown when a session opens; the rest are loaded, switched off
SESSION_SHOWN = 20
#: each mode's ligand carbons, in turn: (PyMOL colour, VMD ColorID)
SESSION_COLOURS = (("yellow", 4), ("magenta", 27), ("green", 7), ("orange", 3), ("cyan", 10),
                   ("salmon", 13), ("purple", 11), ("lime", 12), ("slate", 0), ("wheat", 5),
                   ("pink", 9), ("teal", 19))  # fmt: skip


def _index_ranges(ids, base: int, to: str, sep: str) -> str:
    """``[3, 4, 5, 9]`` as ``3-5+9`` (PyMOL, base 1) or ``2 to 4 8`` (VMD)."""
    ids = sorted(int(i) + base for i in ids)
    runs, start = [], None
    for k, i in enumerate(ids):
        if start is None:
            start = i
        if k + 1 == len(ids) or ids[k + 1] != i + 1:
            runs.append(str(start) if start == i else f"{start}{to}{i}")
            start = None
    return sep.join(runs)


def _write_sessions(out, poses, ligand: str) -> None:
    """A PyMOL and a VMD session over the medoids, biggest mode first.

    Each mode is one object: the protein as a cartoon, the pocket (whole
    residues within 5 A of the ligand) as sticks, the ligand as sticks with its
    carbons in a colour of its own.  Hydrogens are shown only where they are
    polar.  boonza picks the atoms, and both sessions name them by index, so
    ``ligand`` is boonza's selection syntax and the two viewers show the same.

    Each is loaded from ``structures/`` by a relative path, so the folder can
    be copied off a cluster as it is and opened where the eyes are.
    """
    from pathlib import Path

    polar = "(not hydrogen or withinbonds 1 of (element N O S))"
    pml = ["# boonza modes: run from this folder with  pymol session.pml",
           "set retain_order, 1", "bg_color white", "set cartoon_side_chain_helper, 1",
           "set stick_radius, 0.2", "set valence, 1"]  # fmt: skip
    vmd = ["# boonza modes: run from this folder with  vmd -e session.vmd",
           "display projection orthographic", "color Display Background white",
           "axes location off", "color Element C silver"]  # fmt: skip
    first = None
    for k, (pose, s) in enumerate(poses):
        lig = f"same residue as ({ligand})"
        if not len(s.select(lig).ids):
            raise ValueError(f"{pose.name}: no atoms in the ligand selection {ligand!r}")
        # 'same residue as' takes everything after it, so it is closed off
        # before the polar filter, or the filter is undone by the expansion
        pocket = s.select(f"(same residue as (polymer and not ({lig}) and within 5 of ({lig})))"
                          f" and {polar}").ids  # fmt: skip
        carbons = s.select(f"({lig}) and carbon").ids
        rest = s.select(f"({lig}) and not carbon and {polar}").ids
        name, (pcol, vcol) = pose.stem, SESSION_COLOURS[k % len(SESSION_COLOURS)]

        def pyidx(ids, o=name):
            return f"({o} and index {_index_ranges(ids, 1, '-', '+')})" if len(ids) else "none"

        def vmidx(ids):
            return f"index {_index_ranges(ids, 0, ' to ', ' ')}" if len(ids) else "none"

        pml += [f"load structures/{pose.name}, {name}", f"hide everything, {name}",
                f"show cartoon, {name} and polymer.protein",
                f"color gray80, {name} and elem C",
                f"show sticks, {pyidx(pocket)} or {pyidx(carbons)} or {pyidx(rest)}",
                f"color {pcol}, {pyidx(carbons)}", f'util.cnc("{name}")']  # fmt: skip
        vmd += [f"mol new structures/{pose.name} waitfor all", "mol delrep 0 top",
                "mol representation NewCartoon", "mol color ColorID 6",
                "mol selection {protein}", "mol material Transparent", "mol addrep top",
                "mol representation Licorice 0.2 12 12", "mol color Element",
                f"mol selection {{{vmidx(pocket)}}}", "mol material Opaque", "mol addrep top",
                "mol representation Licorice 0.25 12 12", f"mol color ColorID {vcol}",
                f"mol selection {{{vmidx(carbons)}}}", "mol addrep top",
                "mol color Element", f"mol selection {{{vmidx(rest)}}}", "mol addrep top",
                f"mol rename top {name}"]  # fmt: skip
        if k >= SESSION_SHOWN:
            pml.append(f"disable {name}")
            vmd.append("mol off top")
        if first is None:
            first = pyidx(carbons) if len(carbons) else name
    if first is not None:
        pml.append(f"orient {first}")
    pml.append("save session.pse")
    vmd.append("display resetview")
    Path(out, "session.pml").write_text("\n".join(pml) + "\n", encoding="utf-8")
    Path(out, "session.vmd").write_text("\n".join(vmd) + "\n", encoding="utf-8")


def _probes(args) -> int:
    """What each probe touches, residue by residue."""
    import json
    from pathlib import Path

    import boonza

    from .probemap import probe_contacts
    from .trajectory import open_trajectory

    runs, probes = [], []
    for d in args.workdir:
        found = list(args.probes) if args.probes else None
        if found is None:
            for candidate in (Path(d) / "probes.json", Path(d).parent / "probes.json"):
                if candidate.is_file():
                    found = json.loads(candidate.read_text(encoding="utf-8"))["probes"]
                    break
        if found is None:
            raise ValueError(f"{d} has no probes.json, so name the probes with --probes: it "
                             "is not a run of a coarse-grained 'boonza swim'")  # fmt: skip
        probes += [p for p in found if p not in probes]
        own = boonza.load(str(Path(d) / "solvated.dms"), without_tables=True)
        runs.append((own, open_trajectory(str(Path(d) / "trajectory.dcd"), own)))
    m = probe_contacts(runs[0][0], runs, probes, cutoff=args.cutoff, stride=args.stride,
                       periodic=not args.no_pbc)  # fmt: skip
    print(f"{len(runs)} runs, {m.frames} frames, {len(m.probes)} probes over "
          f"{len(m.residues)} residues; contact within {args.cutoff:g} A")  # fmt: skip
    by = "side chain" if args.by == "side-chain" else "probe"
    labels, matrix = (m.probes, m.contacts) if by == "probe" else m.side_chains()
    print(f"\n{by:10s} residues it touches most (share of frames)")
    import numpy as np

    for k, label in enumerate(labels):
        order = np.argsort(-matrix[:, k])[: args.top]
        best = ", ".join(f"{m.residues[r][2]}{m.residues[r][1]} {100 * matrix[r, k]:.0f}%"
                         for r in order if matrix[r, k] > 0)  # fmt: skip
        print(f"  {label:10s} {best or 'nothing it touched'}")
    if args.out:
        m.to_csv(args.out)
        print(f"\nwrote {args.out}: a residue by probe table")
    return 0


def _sites(args) -> int:
    import json

    if not args.workdir and not (args.system and args.traj):
        raise ValueError("give SYSTEM with --traj, or --workdir for runs of their own")
    from pathlib import Path

    import boonza

    from .trajectory import open_trajectory

    reference = _load(args.reference) if args.reference else None
    if args.workdir:  # each brings its own system: only the protein must match
        runs = []
        for d in args.workdir:
            # --shell surface needs the force field's sizes, which are in the
            # .dms the run brought with it: its tables are skipped for speed, so
            # asking for the surfaces is asking for them to be read
            own = _run_system(Path(d) / "solvated.dms", typed=args.features,
                              sizes=args.shell != "center")  # fmt: skip
            runs.append((own, open_trajectory(str(Path(d) / "trajectory.dcd"), own)))
        system = runs[0][0]
    else:
        system = _load(args.system)
        runs = [open_trajectory(path, system) for path in args.traj]
    _cg_selections(args, system, args.workdir)
    if args.interval_ns is None and args.workdir:
        args.interval_ns = _interval_of(args.workdir)
    from .md.config import TEMPERATURE

    if args.temperature is None:
        # the dG is in kT, so it is the temperature the probes swam at, which the
        # run wrote down.  Without a run to ask, the same default boonza md has
        args.temperature = (_temperature_of(args.workdir) if args.workdir else None) or TEMPERATURE
    runs = _over_ns(runs, args)
    from .probemap import SOLVENT_NAMES

    # the receptor is what is left without the ligand and the solvent -- by what they
    # are as well as by the coarse-grained names: an all-atom water called SOL or TIP3
    # is in no list of names, and a pocket measured against the water around the
    # protein is measured against the wrong thing
    pocket_protein = args.receptorsel or (
        f"not ({args.ligandsel}) and not (water or ions) "
        f"and not resname {' '.join(SOLVENT_NAMES)}")  # fmt: skip
    found = boonza.sites(system, runs, reference, ligand=args.ligandsel, align=args.alignsel,
                         spacing=args.spacing, enrichment=args.enrichment,
                         periodic=not args.no_pbc, glue=args.gluesel,
                         pocket_protein=pocket_protein, rank=args.rank,
                         radius=args.radius, shell=args.shell,
                         **({} if args.buried is None else {"buried": args.buried}),
                         **({} if args.min_volume is None
                            else {"min_volume": args.min_volume}))  # fmt: skip
    frames = len(found.centroids)
    bulk = int((found.labels < 0).sum())
    topologies = len({own.natoms for own in found.systems}) if found.systems else 1
    extra = f" over {topologies} topologies" if topologies > 1 else ""
    print(f"{len(runs)} runs, {frames} pooled frames{extra}; {100 * bulk / frames:.1f}% in bulk")
    if found.drift is not None and len(found.drift):
        # every site and every pocket is measured in the reference's frame, so a
        # protein that changes shape measures them against a shape it no longer has
        moved = np.asarray(found.drift, float)
        worst = float(moved.max())
        where = "the structure the sites are measured in"
        if worst >= 2.0:
            print(f"  the protein moved {np.median(moved):.1f} A from {where} "
                  f"({moved.min():.1f} to {worst:.1f}):\n  its pockets are measured against a "
                  "shape the run no longer has.  Hold the fold -- the elastic\n  network, "
                  "--dihedral-restraint ss -- or analyse the frames before it "
                  "moved")  # fmt: skip
        else:
            print(f"  the protein stayed within {worst:.1f} A of {where}")
    maps, spots, scored = {}, [], {}
    if args.features:  # before the table, so one table carries the scores too
        print("typing each probe's atoms for the feature maps (a second pass over the frames)",
              flush=True)  # fmt: skip
        maps = boonza.feature_maps(system, runs, reference, ligand=args.ligandsel,
                                   align=args.alignsel, spacing=args.spacing,
                                   periodic=not args.no_pbc, glue=args.gluesel,
                                   backbone=args.feature_backbone)  # fmt: skip
        spots = boonza.hotspots(maps, enrichment=2.0 * args.enrichment)
        from boonza.pharmacophore import DSCORE

        for k, site in enumerate(found):
            score, philic = boonza.site_score(site, maps)
            if not np.isnan(score):  # a site with no pocket has nothing to score
                scored[k] = (philic, score, boonza.site_score(site, maps, DSCORE)[0])
    known = {}
    if args.holo:  # a crystal structure of the same protein with something bound
        from boonza.sites import DCA_HIT, dca, dcc, dpa, known_ligand

        # the frame the sites are measured in, which is the first run's own
        # system where no reference was given
        frame = reference if reference is not None else (found.systems or [system])[0]
        lig, how = known_ligand(_load(args.holo), frame, args.holo_ligand)
        print(f"{Path(args.holo).name}: {how['ligand']}, {how['atoms']} heavy atoms, chain "
              f"{how['chain']}; its backbone fits this run's to {how['fit_rmsd']:.2f} A "
              f"over {how['paired']} residues")  # fmt: skip
        from boonza.pockets.overlap import grid_pocket, volume_overlap

        for k, site in enumerate(found):
            # LVC and PVN as boonza cavity measures a pocket: the site's cells as cubes
            pts = site.pocket_points()
            vol = (
                volume_overlap(grid_pocket(pts, site.grid_spacing), lig)
                if len(pts)
                else {"ligand_volume_covered": 0.0, "pocket_volume_near_ligand": 0.0}
            )
            lvc = round(vol["ligand_volume_covered"], 3)
            pvn = round(vol["pocket_volume_near_ligand"], 3)
            known[k] = {
                "DCA": dca(site, lig),
                "DCC": dcc(site, lig),
                "LVC": lvc,
                "PVN": pvn,
                "fill": round(float(np.sqrt(lvc * pvn)), 3),
                "DPA": dpa(site, lig),
            }
        hit = [k for k, m in known.items() if m["DCA"] <= DCA_HIT]
        best = max(known, key=lambda k: known[k]["LVC"], default=None)
        if hit:
            print(f"  site {hit[0] + 1} is that ligand's, by DCA: its centre is "
                  f"{known[hit[0]]['DCA']:.1f} A from the nearest of its atoms")  # fmt: skip
        elif best is not None and known[best]["LVC"] > 0:
            print(f"  no site's centre is within {DCA_HIT:g} A of it; site {best + 1} covers the "
                  f"most of its volume, {100 * known[best]['LVC']:.0f}% (LVC)")  # fmt: skip
        else:
            print("  no site is anywhere near it: nothing found what the crystal shows")
    rates = {}
    if args.interval_ns:  # the dwell times come from the frames already in hand
        for k in range(len(found)):
            try:
                rates[k] = boonza.kinetics(system, found, k, interval_ns=args.interval_ns,
                                           temperature=args.temperature,
                                           hysteresis=args.hysteresis)  # fmt: skip
            except ValueError as e:
                print(f"site {k + 1}: no rates ({e})")
    pooled = any(site.runs > 1 for site in found)

    def header() -> str:
        """The table's columns; ``row`` fills them in the same order.

        A column only appears where there is something in it: no scores without
        ``--features``, no rates without an interval between frames, no ``runs``
        until more than one run is pooled.
        """
        out = [f"{'site':>4}", f"{'occupied':>8}", f"{'pocket':>9}", f"{'burial':>6}"]
        if scored:
            out += [f"{'philic':>6}", f"{'score':>6}", f"{'Dscore':>6}"]
        if pooled:
            out.append(f"{'runs':>5}")
        out += [f"{'copies':>6}", f"{'arrivals':>8}"]
        if rates:
            out += [f"{'exits':>5}", f"{'stay_ns':>7}", f"{'dG':>6}", f"{'KD_mM':>9}"]
        if known:
            out += [f"{'DCA':>6}", f"{'DCC':>6}", f"{'LVC':>5}", f"{'PVN':>5}", f"{'fill':>5}",
                    f"{'DPA':>6}"]  # fmt: skip
        return " ".join([*out, "centre"])

    def row(k: int, site) -> str:
        """Everything measured about one site, in one line: how often it was held,
        the pocket it sits in, what that pocket asks for, and how fast it fills
        and empties."""
        out = [f"{k + 1:4d}", f"{100 * site.occupancy:7.1f}%",
               f"{(f'{site.volume:.0f} A^3' if site.volume else '-'):>9}",
               _cell(site.burial if site.volume else None, "6.2f")]  # fmt: skip
        if scored:
            philic, score, drug = scored.get(k, (None, None, None))
            out += [_cell(philic, "6.2f"), _cell(score, "6.2f"), _cell(drug, "6.2f")]
        if pooled:
            out.append(f"{site.runs:5d}")
        out += [f"{site.copies:6d}", f"{site.arrivals:8d}"]
        if rates:
            r = rates.get(k)
            out += [_cell(r and r.events, "5d"), _cell(r and r.residence_ns, "7.1f"),
                    _cell(r and r.dG, "+6.2f"), _cell(r and 1e3 * r.KD, "9.1e")]  # fmt: skip
        if known:
            m = known.get(k, {})
            out += [_cell(m.get("DCA"), "6.1f"), _cell(m.get("DCC"), "6.1f"),
                    _cell(m.get("LVC"), "5.2f"), _cell(m.get("PVN"), "5.2f"),
                    _cell(m.get("fill"), "5.2f"), _cell(m.get("DPA"), "6.1f")]  # fmt: skip
        return " ".join([*out, " ".join(f"{x:7.1f}" for x in site.pocket_center())])

    print(header())
    for k, site in enumerate(found):
        print(row(k, site))
    if not len(found):
        print("no site is visited more than bulk solvent would explain")
    elif scored:
        print(f"  score and Dscore are SiteMap's shape -- 0.0733 sqrt(n) + 0.6688 burial"
              f" - 0.20 philic,\n  and 0.094, 0.60, -0.324 for Dscore -- over the pocket's n"
              f" cells of {args.spacing:g} A.\n  They rank these pockets against each other, not"
              f" against SiteMap's own 0.8 and 1.0:\n  its n counts site points of its own grid,"
              f" ours cells a probe's atoms reached.")  # fmt: skip
    elif not args.features and any(s.volume for s in found):
        print("  (--features adds the polar share of each pocket and a SiteMap-shaped score)")
    if rates:  # the table has the rate a site is read by; this is the rest of it
        print()
        for rate in rates.values():
            print(rate.summary(number=rate.site + 1))
    if args.features:
        print(f"\n{len(spots)} hotspots: what a pocket asks for, and how many molecules agree")
        placed = 0
        for k, site in enumerate(found):
            near = boonza.wanted(spots, site.center)
            if not near:
                continue
            placed += 1
            print(f"  site {k + 1}:")
            for h in near[:5]:
                print(f"    {h.family:12s} {h.ligands:3d} ligands, {h.enrichment:6.0f}x bulk, "
                      f"radius {h.radius:.1f} A")  # fmt: skip
        if spots and not placed:  # hotspots of their own, where no site settled
            print("  none of them sits in a site; the strongest, wherever they are:")
            for h in sorted(spots, key=lambda h: -h.enrichment)[:10]:
                centre = " ".join(f"{x:7.1f}" for x in h.center)
                print(f"    {h.family:12s} {h.ligands:3d} ligands, {h.enrichment:6.0f}x bulk, "
                      f"radius {h.radius:.1f} A  {centre}")  # fmt: skip
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if spots:
            boonza.write_hotspots(out / "hotspots.pdb", spots)
            for fam, grid in maps.items():
                if len(getattr(grid, "places", ())):
                    grid.write_dx(out / f"{fam.lower()}.dx")
        # every setting the numbers below depend on, so a sites.csv can be traced
        # back to the command that wrote it: two of them with different --buried
        # are otherwise the same file with different numbers in it
        doc = {"runs": [str(x) for x in args.traj], "frames": frames, "bulk": bulk,
               "spacing": args.spacing, "enrichment": args.enrichment,
               "interval_ns": args.interval_ns, "ligand": args.ligandsel,
               "settings": _sites_settings(args, found), "sites": []}  # fmt: skip
        for k, site in enumerate(found):
            doc["sites"].append({"rank": k + 1, "center": site.center.tolist(),
                                 "pocket_centre": site.pocket_center().tolist(),
                                 "occupancy": site.occupancy,
                                 "copy_frames": site.copy_frames, "volume": site.volume,
                                 "burial": site.burial,
                                 "runs": site.runs, "copies": site.copies,
                                 "arrivals": site.arrivals, "spread": site.spread,
                                 "frames": found.frames(k).tolist()})  # fmt: skip
            if k in scored:
                philic, score, drug = scored[k]
                doc["sites"][k].update({"philic": philic, "score": score, "dscore": drug})
            if k in known:
                doc["sites"][k].update(known[k])
        for rate in rates.values():
            doc["sites"][rate.site].update(
                {"dG": rate.dG, "dG_interval": list(rate.dG_interval), "KD": rate.KD,
                 "k_on": rate.k_on, "k_off": rate.k_off, "residence_ns": rate.residence_ns,
                 "departures": rate.events, "arrivals_measured": rate.arrivals,
                 "bound_ns": rate.bound_ns, "unbound_ns": rate.unbound_ns,
                 "concentration_M": rate.concentration,
                 "occupancy_from_frames": rate.occupancy,
                 "occupancy_from_rates": rate.occupancy_from_rates,
                 "consistent": rate.consistent})  # fmt: skip
        (out / "sites.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        _write_sites_csv(out / "sites.csv", doc["sites"], args.interval_ns)
        if found.drift is not None and len(found.drift):
            _write_rmsd_csv(out / "rmsd.csv", found, args.interval_ns)
        found.density.write_dx(out / "density.dx")
        peak = float(found.density.enrichment.max())
        shape = None
        if found.occupancy is not None:  # where the atoms reach: the pockets' shape
            shape = found.occupancy.density(found.volume)
            shape.write_dx(out / "occupancy.dx")
            pockets = 0
            for k, site in enumerate(found):  # one map per site: its pocket alone
                if site.cells is None or not len(site.cells):
                    continue
                # a mask, not the enrichment: the question a pocket map answers is
                # where the pocket is, and an isosurface of enrichment inside it
                # shows the cells the probes visited most, which looks scattered.
                # occupancy.dx is there for how hot each cell is.
                mask = np.zeros(found.occupancy.counts.size)
                mask[site.cells] = 1.0
                shape.write_dx(out / f"pocket{k + 1}.dx", mask.reshape(found.occupancy.dims))
                pockets += 1
        extra = " and the feature maps" if spots else ""
        where = ("sites.json, sites.csv, rmsd.csv, density.dx"
                 + (", occupancy.dx" if shape else ""))  # fmt: skip
        print(f"\nwrote {where}{extra} to {out} (centroids peak {peak:.0f}x bulk"
              + (f", atoms {float(shape.enrichment.max()):.0f}x)" if shape else ")"))  # fmt: skip
        if shape is not None and pockets:
            from boonza.sites import POCKET_LEVEL

            print(f"  pocket<rank>.dx ({pockets} of them) are masks of the pockets, one value "
                  f"inside each: draw them at {POCKET_LEVEL:g}\n  for the whole volume that was "
                  "reported, which is what sites.pml and sites.tcl do")  # fmt: skip
        # the structure the sites are measured in, without what fills the box, so the folder
        # can be drawn without the run: the reference, or the first run's own system
        frame = reference if reference is not None else (found.systems or [system])[0]
        keep = "not (water or ions)"
        if args.ligandsel:
            keep += f" and not (same residue as ({args.ligandsel}))"
        try:
            drawn = frame.clone(frame.select(keep).ids)
        except Exception:  # a selection this structure cannot answer: draw it all
            drawn = frame
        boonza.write_viewer_scripts(out, found.sites, structure=drawn)
        _viewer_hint(args, out, system)
    return 0


#: The columns of sites.csv, and the key each one takes from sites.json.  Every
#: number the three printed tables hold is here.  The first ones are boonza cavity's
#: (pockets.csv), with its names, order and meaning: rank (1 = first under --rank), the
#: pocket's volume (V, A^3), with a holo ligand DCA and DCC (A, from the pocket's centre),
#: LVC, PVN and fill (boonza.pockets.overlap, the pocket's cells as cubes), the pocket's
#: centre, and how often the site is held (occupied: the share of frames a probe sits in
#: it, where cavity's occupancy is the share a pocket is open in).  The rest are the
#: site's own, with units in the name where the printed line carries them in its text.
_SITE_COLUMNS = (("rank", "rank"), ("V", "volume"), ("DCA", "DCA"), ("DCC", "DCC"),
                 ("LVC", "LVC"), ("PVN", "PVN"), ("fill", "fill"),
                 ("centre_x", "centre_x"), ("centre_y", "centre_y"), ("centre_z", "centre_z"),
                 ("occupied", "occupancy"), ("DPA", "DPA"), ("of_pool", "copy_frames"),
                 ("burial", "burial"), ("philic", "philic"),
                 ("score", "score"), ("Dscore", "dscore"), ("runs", "runs"),
                 ("copies", "copies"), ("arrivals", "arrivals"), ("spread", "spread"),
                 ("interval_ns", "interval_ns"),
                 ("dG_kcal", "dG"), ("dG_low", "dG_low"), ("dG_high", "dG_high"),
                 ("KD_mM", "KD_mM"), ("k_on_per_M_per_ns", "k_on"), ("k_off_per_ns", "k_off"),
                 ("residence_ns", "residence_ns"), ("departures", "departures"),
                 ("arrivals_measured", "arrivals_measured"), ("bound_ns", "bound_ns"),
                 ("unbound_ns", "unbound_ns"), ("concentration_mM", "concentration_mM"),
                 ("bound_frac_frames", "occupancy_from_frames"),
                 ("bound_frac_rates", "occupancy_from_rates"),
                 ("rates_agree", "consistent"))  # fmt: skip


def _sites_settings(args, found) -> dict:
    """What the analysis was asked for, beside what it found.

    The defaults move with the model and with what a run wrote down -- the
    temperature comes from the run, the interval from its settings -- so what
    was asked for is not what the command line says, and reading it back off the
    output is the only honest record of it.
    """
    from . import __version__
    from .sites import BURIED, MIN_VOLUME

    return {
        "boonza": __version__,
        "spacing": args.spacing,
        "enrichment": args.enrichment,
        "radius": args.radius,
        "shell": args.shell,
        "rank": args.rank,
        "buried": BURIED if args.buried is None else args.buried,
        "min_volume": MIN_VOLUME if args.min_volume is None else args.min_volume,
        "hysteresis": args.hysteresis,
        "temperature": args.temperature,
        "interval_ns": args.interval_ns,
        "ligand": args.ligandsel,
        "align": args.alignsel,
        "periodic": not args.no_pbc,
        "features": bool(args.features),
        "feature_backbone": bool(getattr(args, "feature_backbone", False)),
        "from_ns": args.from_ns,
        "until_ns": args.until_ns,
        "every_ns": args.every_ns,
        "holo": str(args.holo) if args.holo else None,
        "holo_ligand": args.holo_ligand if args.holo else None,
        "workdir": [str(w) for w in args.workdir] if args.workdir else None,
        "runs": len(found.systems) if found.systems else 1,
    }


def _write_sites_csv(path, sites, interval_ns=None) -> None:
    """Every number sites.json holds about a site, one row each.

    The three things boonza sites prints -- how often a site was held, its rates,
    its score -- are one row here, which is what a spreadsheet or a dataframe
    wants, and the occupancies are fractions rather than the percentages a table
    reads better in.  A column a run has nothing for -- no score without
    ``--features``, no rates without an interval between frames -- is left empty
    rather than filled with a nought that would average into the next plot.
    """
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([name for name, _ in _SITE_COLUMNS])
        for k, site in enumerate(sites):
            row = {**site, "rank": k + 1, "interval_ns": interval_ns}
            row.update(zip(("centre_x", "centre_y", "centre_z"), site["pocket_centre"],
                           strict=True))  # fmt: skip
            low, high = site.get("dG_interval") or (None, None)
            row.update(dG_low=low, dG_high=high)
            # the rates are printed in mM, where they are read in M: say which
            for name, key in (("KD_mM", "KD"), ("concentration_mM", "concentration_M")):
                if site.get(key) is not None:
                    row[name] = 1e3 * site[key]
            writer.writerow([_csv_number(row.get(key)) for _, key in _SITE_COLUMNS])


def _cell(value, spec: str) -> str:
    """A number in its column, or a dash as wide where there is nothing to say.

    A site with no pocket has no burial, and a site nothing left has no rate: a
    nought in either column would be read as a measurement.
    """
    if value is None or value is False or (isinstance(value, float) and not np.isfinite(value)):
        return f"{'-':>{len(f'{0:{spec}}')}}"  # as wide as the number would have been
    return f"{value:{spec}}"


def _write_rmsd_csv(path, found, interval_ns=None) -> None:
    """How far the protein is from the structure the sites are measured in, frame
    by frame.

    Every site and every pocket lives in the reference's frame of reference, so
    this is the trace that says how much to believe them: a run that wanders
    measures its pockets against a shape it has left behind.  It is the backbone
    the frames were fitted on -- alpha carbons, or the beads a coarse-grained
    model puts there -- after the fit, so a rigid protein reads near zero however
    far it has travelled or turned.
    """
    import csv

    runs = (found.drift_runs if found.drift_runs is not None
            else np.zeros(len(found.drift), np.int64))  # fmt: skip
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "frame", "time_ns", "rmsd_A"])
        counts: dict[int, int] = {}
        for run, rmsd in zip(runs.tolist(), np.asarray(found.drift, float).tolist(), strict=True):
            frame = counts.get(run, 0)
            counts[run] = frame + 1
            when = f"{(frame + 1) * interval_ns:.6g}" if interval_ns else ""
            writer.writerow([run, frame, when, f"{rmsd:.3f}"])


def _csv_number(value) -> str:
    """A number as short as it can be said without losing it, and nothing at all
    for what was not measured."""
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, float):
        return str(value)
    if not np.isfinite(value):
        return ""  # a rate with no departures to measure it from: not nan, nothing
    return f"{value:.6g}"


def _window_of(frames: int, interval_ns, first_ns, until_ns, every_ns=None):
    """The frames of a run between ``first_ns`` and ``until_ns``, as a slice.

    A frame is written every ``interval_ns``, the first at ``interval_ns`` and
    not at zero, so the frame holding time t is t/interval - 1: asking for the
    first 100 ns of a run reported every 0.1 gets frames 0 to 999, which are the
    frames at 0.1 to 100.0 ns.

    ``every_ns`` reads one frame that far apart instead of all of them, which
    asks how finely a run has to be read rather than how much of it.  It is in
    nanoseconds and not in frames because the spacing is what the dwell and the
    rates are measured against: a stride that left the interval where it was
    would report a residence time short by exactly the stride.
    """
    if first_ns is None and until_ns is None and every_ns is None:
        return slice(None)
    if not interval_ns:
        raise ValueError(
            "--from-ns, --until-ns and --every-ns need to know how far apart the frames "
            "are: give --interval-ns, or --workdir, which reads it"
        )
    lo = 0 if first_ns is None else max(int(round(float(first_ns) / interval_ns)) - 1, 0)
    hi = frames if until_ns is None else min(int(round(float(until_ns) / interval_ns)), frames)
    step = 1
    if every_ns is not None:
        step = int(round(float(every_ns) / interval_ns))
        if step < 1:
            raise ValueError(
                f"--every-ns {float(every_ns):g} is finer than the run itself, whose frames "
                f"are {interval_ns:g} ns apart"
            )
    if hi - lo < 1:
        raise ValueError(
            f"no frames between {first_ns or 0} and {until_ns} ns: the run is {frames} "
            f"frames of {interval_ns} ns"
        )
    return slice(lo, hi, step)


def _over_ns(runs, args):
    """``runs`` cut to the window asked for, and what that came to, said once.

    A run is read over part of itself to ask what more of it was worth -- whether
    200 ns of probes found what 50 would have, and whether every frame was
    needed to see it.  The trajectories slice lazily, so the frames outside the
    window are never read.
    """
    first_ns, until_ns = getattr(args, "from_ns", None), getattr(args, "until_ns", None)
    every_ns = getattr(args, "every_ns", None)
    if first_ns is None and until_ns is None and every_ns is None:
        return runs
    out, said = [], None
    for run in runs:
        own, traj = run if isinstance(run, tuple) else (None, run)
        window = _window_of(len(traj), args.interval_ns, first_ns, until_ns, every_ns)
        cut = traj[window]
        said = said or (window, len(traj), len(cut))
        out.append((own, cut) if own is not None else cut)
    window, whole, kept = said
    spacing = args.interval_ns * window.step
    print(
        f"over {kept} of {whole} frames: {(window.start + 1) * args.interval_ns:g} to "
        f"{window.stop * args.interval_ns:g} ns"
        + (f", one every {spacing:g} ns" if window.step > 1 else "")
    )
    # the spacing is what the dwell, the residence times and the rates are
    # measured against, so a run read every tenth frame is a 1 ns run here
    args.interval_ns = spacing
    return out


def _run_system(path, typed: bool = False, sizes: bool = False):
    """A run's system for an analysis: its structure, and its force field only
    where something needs it.

    The tables are the slow part of a .dms and an analysis reads the structure,
    so they are skipped -- but not ``structure_only``, which would drop the
    pseudo particles (Martini's virtual sites, CHARMM's lone pairs) the
    trajectory still carries.

    ``typed`` is for the feature maps: Martini says what a bead stands for in
    the bead's name, where SIRAH says it in the force field's type, so a SIRAH
    run has to bring its nonbonded table along to be typed at all.

    ``sizes`` is for how wide a particle is, which is in that same table and is
    in the file whatever the analysis asked for: nothing but the table says a
    bead reaches 2.35 A rather than a heavy atom's 1.7, and no name does.
    """
    import boonza

    if sizes:
        return boonza.load(str(path))  # the nonbonded terms are the sizes
    s = boonza.load(str(path), without_tables=True)
    if typed and len(s.select("name GN GC GO").ids):
        return boonza.load(str(path))  # SIRAH: its chemistry is in its types
    return s


def _setting_of(workdirs, key):
    """One setting from the runs' own files, or None if they disagree about it.

    A run writes what it was told to do, so the analysis can read it rather than
    be told again: every time a rate is reported in is frames times the interval,
    and every dG is in kT, so taking both from the run beats typing them and
    being out by a factor of ten or by twelve degrees.
    """
    import tomllib
    from pathlib import Path

    found = set()
    for d in workdirs:
        for name in (Path(d) / "final.toml", Path(d) / "md.toml", Path(d).parent / "md.toml"):
            if name.is_file():
                try:
                    settings = tomllib.loads(name.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                if key in settings:
                    found.add(float(settings[key]))
                    break
    return found.pop() if len(found) == 1 else (sorted(found) if found else None)


def _interval_of(workdirs):
    """The ns between frames, from the runs' own settings; None if they disagree."""
    got = _setting_of(workdirs, "production_report_interval_ns")
    if isinstance(got, float):
        print(f"frames are {got:g} ns apart (the runs' own "
              f"production_report_interval_ns); --interval-ns overrides it")  # fmt: skip
        return got
    if got:
        print(f"the runs report frames at different intervals ({got} ns): no rates "
              "without --interval-ns")  # fmt: skip
    return None


def _temperature_of(workdirs):
    """The K the runs were at, from their own settings; None if they disagree.

    A dG is in kT, so the temperature the analysis uses has to be the one the
    probes swam at: twelve degrees is four percent of every dG and KD reported.
    """
    got = _setting_of(workdirs, "temperature")
    if isinstance(got, float):
        print(f"the runs were at {got:g} K (their own temperature); "
              f"--temperature overrides it")  # fmt: skip
        return got
    if got:
        print(f"the runs were at different temperatures ({got} K): "
              f"give --temperature")  # fmt: skip
    return None


#: What a box holds that a viewer should throw away: Martini's water and ions,
#: then SIRAH's, then an all-atom box's.  Bulk only -- a magnesium or a zinc is
#: usually part of the structure rather than part of the solvent, and a run that
#: holds one wants to see it.
_VIEWER_SOLVENT = ("W", "WF", "WN", "WT4", "WLS", "ION", "NaW", "KW", "ClW",
                   "HOH", "WAT", "TIP3", "SOL", "SPC", "NA", "CL", "K", "SOD",
                   "CLA", "POT")  # fmt: skip

#: The backbone beads that say a coarse-grained file still calls them what the
#: run does -- a view file written before boonza stopped renaming them does not.
_VIEWER_BEADS = ("BB", "GC", "GN", "GO")


def _still_named(dms, beads) -> bool:
    """Whether a view file calls its beads what the run's system calls them.

    One written before boonza stopped renaming the backbone to ``CA`` holds
    beads a viewer mis-bonds, which is the one thing the file exists to avoid,
    so such a run is pointed back at its ``solvated.dms``.  The names come
    straight out of the .dms, which is a SQLite database, rather than by loading
    it: this is a hint, not a pass over an all-atom box.
    """
    import sqlite3

    if not beads:
        return True  # an all-atom run renames nothing
    try:
        with sqlite3.connect(f"file:{dms}?mode=ro", uri=True) as db:
            held = {str(row[0]) for row in db.execute("select distinct name from particle")}
    except sqlite3.Error:  # not readable as one: let the viewer say so
        return True
    return bool(set(beads) & held)


def _ligand_flag(system, selection: str) -> tuple[str, str]:
    """``--ligand`` for vizard and for pizard, as short as the system allows.

    A chain of their own says it in two words, which is what a swim gives the
    probes; a list of 105 residue names is a line no one can read, so it is
    left to probes.json rather than printed.
    """
    if not selection:
        return "", ""
    try:
        ids = system.select(selection).ids
        chains = {str(system.chains["name"][c]) for c in
                  {int(system.residues["chain"][r]) for r in
                   {int(system.atoms["residue"][a]) for a in ids.tolist()}}}  # fmt: skip
    except Exception:  # noqa: BLE001 - a selection the system cannot answer is not a hint
        chains = set()
    if len(chains) == 1:
        only = chains.pop()
        if only and len(system.select(f"chain {only}").ids) == len(ids):
            return f'--ligand "chain {only}"', f'--ligand "chain {only}"'
    if len(selection) <= 50:
        names = selection.split()
        pml = f'--ligand "resn {"+".join(names[1:])}"' if names[:1] == ["resname"] else \
              f'--ligand "{selection}"'  # fmt: skip
        return f'--ligand "{selection}"', pml
    return "", ""  # the names are in probes.json; a truncated flag would be worse


def _viewer_hint(args, out, system=None) -> None:
    """Say how to look at what was just written, with the commands to type.

    Neither VMD nor PyMOL reads a bead file of its own, so the session comes
    from viswizard -- vizard for VMD, pizard for PyMOL -- and the maps are
    sourced into it.  ``view.dms`` is what a run writes for this, whatever the
    model; a run built before boonza stopped renaming beads for a viewer is
    pointed back at its ``solvated.dms``, which was always right.
    """
    from pathlib import Path

    beads = [b for b in _VIEWER_BEADS
             if system is not None and len(system.select(f"name {b}").ids)]  # fmt: skip
    structure = trajectory = None
    if getattr(args, "workdir", None):
        here = Path(args.workdir[0])  # as it was given: a relative path stays relative
        structure, trajectory = here / "solvated.dms", here / "trajectory.dcd"
        view = here / "view.dms"
        if view.is_file() and _still_named(view, beads):
            structure = view  # what a run writes to be looked at
    elif getattr(args, "system", None):
        structure = Path(args.system)
        trajectory = Path(args.traj[0]) if getattr(args, "traj", None) else None
    # the scripts name their files in full, so neither viewer has to be in that
    # directory and nothing has to be changed into it
    session = f"source {out / 'sites.tcl'}", f"@{out / 'sites.pml'}"
    # ChimeraX and boonza view read the folder alone: it holds the structure the sites are in
    shape = next((f.name for f in sorted(Path(out).glob("structure.*"))), None)
    if shape is not None:
        maps = sorted(Path(out).glob("pocket*.dx"), key=lambda f: int(f.stem[6:] or 0))
        print(f"\nto look at them in ChimeraX:  open {out / 'sites.cxc'}")
        print(
            f"in boonza view (from {out}):  boonza view {shape} sites.pdb "
            f"{' '.join(f.name for f in maps)} density.dx --script sites.py"
        )
    print("\nto look at them (viswizard sets the session up; neither viewer reads beads alone):")
    if structure is None:
        print(f"  in the session:  {session[0]}     (PyMOL: {session[1]})")
        return
    vmd_lig, pml_lig = _ligand_flag(system, args.ligandsel) if system is not None else ("", "")
    where = f"{structure}{f' {trajectory}' if trajectory else ''}"
    strip = _VIEWER_SOLVENT
    both = (("vizard", vmd_lig, f'resname {" ".join(strip)}', session[0]),
            ("pizard", pml_lig, f'resn {"+".join(strip)}', session[1]))  # fmt: skip
    for viewer, lig, names, how in both:
        flags = " ".join(x for x in (lig, f'--strip "{names}"') if x)
        print(f"  {viewer} {where} {flags}  # then: {how}")


def _summarize(args) -> int:
    import boonza

    s = _load(args.file)
    summary = boonza.summarize(s, focus=args.focus, cutoff=args.cutoff, max_items=args.max_items)
    print(summary.to_json(indent=1) if args.json else summary, end="" if not args.json else "\n")
    return 0


def _build(args) -> int:
    import boonza

    if args.smiles:
        s = boonza.from_smiles(args.smiles, name=args.name, seed=args.seed,
                               optimize=not args.no_optimize,
                               conformers=args.conformers)  # fmt: skip
    else:
        s = boonza.peptide(args.sequence, conformation=args.conformation, seed=args.seed,
                           optimize=not args.no_optimize)  # fmt: skip
    boonza.save(s, args.output)
    print(f"wrote {args.output}: {s.natoms} atoms, {s.nbonds} bonds, {s.nresidues} residues")
    return 0


def _draw(args) -> int:
    from pathlib import Path

    from .draw import draw, read_smiles

    # a positional that names a file is read as one: `boonza draw series.smi`
    smiles, names = [], []
    for item in [*(args.smiles or []), *([args.input] if args.input else [])]:
        if item != args.input and not Path(item).is_file():
            smiles.append(item)
            names.append("")
            continue
        pairs = read_smiles(Path(item).read_text(encoding="utf-8"))
        if not pairs:
            raise ValueError(f"{item} holds no SMILES")
        smiles += [s for s, _ in pairs]
        names += [n for _, n in pairs]
    if not smiles:
        raise ValueError("give SMILES to draw, or --input a file of them")
    d = draw(smiles, args.output, names=names, size=tuple(args.size), columns=args.columns,
             rows=args.rows, highlight=args.highlight, mcs=args.mcs, align=args.align,
             labels=not args.no_labels)  # fmt: skip
    where = ", ".join(str(f) for f in d.files)
    print(f"wrote {where}: {d.drawn} molecule{'s' if d.drawn != 1 else ''}")
    if d.failures:
        print(f"  {len(d.failures)} could not be read: {', '.join(d.failures[:5])}")
    if args.mcs:
        print(f"  common core: {d.core}" if d.core else "  no common core to mark")
    if args.align:
        print(f"  {d.aligned} of {d.drawn} laid out on the core")
    return 0


def _where(path) -> str:
    """What to say about a parameter file: there it is, or you have to supply it."""
    from pathlib import Path

    path = Path(path)
    if path.is_file():
        return f"{path.name}, which it carries" if path.parent.name == "params" else str(path)
    return f"{path.name}, which is not written"


def _martini_files(args):
    """The parameter files to use: the ones given, else the ones boonza carries
    for the version of Martini asked for."""

    from .martini import NONBONDED_FOR, lipid_files, parameters

    version = 2 if getattr(args, "model", "martini3") == "martini2" else 3
    itp = args.martini_itp or str(parameters(NONBONDED_FOR[version])[0])
    lipids = lipid_files(version, getattr(args, "lipid_itp", None))
    return itp, lipids


def _backmap(args) -> int:
    from pathlib import Path

    import boonza

    cg = _load(args.cg)
    model = boonza.detect_model(cg) if args.model == "auto" else args.model
    if model is None:
        raise ValueError(f"{args.cg}: neither SIRAH's beads nor Martini's by their names; "
                         "say which with --model")  # fmt: skip
    reference = _load(args.reference) if args.reference else None
    frames = args.frame or [-1]
    if args.coordinates:
        trajectory = boonza.open_trajectory(args.coordinates, cg)
        count = len(trajectory)
        picked = [f + count if f < 0 else f for f in frames]
        if any(not 0 <= f < count for f in picked):
            raise ValueError(f"{args.coordinates} has {count} frames (0 to {count - 1}, or "
                             "negative from the end)")  # fmt: skip
    else:
        if args.frame:
            raise ValueError("--frame picks a frame of a trajectory: give one with -c")
        trajectory, picked = None, [None]
    out = Path(args.output)
    for f in picked:
        frame = None if f is None else trajectory[f]
        positions, box = (None, None) if frame is None else (frame.positions, frame.box)
        where = out if len(picked) == 1 else out.with_name(f"{out.stem}_{f:05d}{out.suffix}")
        print(f"{args.cg} ({model})" + ("" if f is None else f" frame {f}") + f" -> {where}")
        aa = boonza.backmap(cg, reference, positions, model=model, box=box,
                            minimize=not args.no_minimize, restraint=args.restraint,
                            probe_side_chains=args.probe_side_chain_only,
                            log=lambda *a: print(" ", *a))  # fmt: skip
        boonza.save(aa, str(where))
    return 0


def _martinize(args) -> int:
    import boonza

    from .martini import FORCEFIELD_FOR

    cys = args.cys if args.cys in ("auto", "none") else float(args.cys)
    version = 2 if args.model == "martini2" else 3
    m = boonza.martinize(_load(args.input), args.selection, ss=args.ss, elastic=args.elastic,
                         elastic_fc=args.elastic_fc, elastic_lower=args.elastic_lower,
                         elastic_upper=args.elastic_upper, elastic_decay=args.elastic_decay,
                         elastic_power=args.elastic_power, elastic_min_fc=args.elastic_min_fc,
                         res_min_dist=args.res_min_dist, cys=cys,
                         trust_connectivity=args.trust_connectivity,
                         neutral_termini=args.neutral_termini, scfix=not args.no_scfix,
                         extdih=args.extdih, forcefield=FORCEFIELD_FOR[version],
                         cofactors=args.cofactors, go=args.go_map or args.go or None,
                         go_eps=args.go_eps,
                         go_low=args.go_low, go_up=args.go_up,
                         go_res_dist=args.go_res_dist)  # fmt: skip
    if args.solvate:
        from .martini import solvate

        m = solvate(m, padding=args.padding, salt=args.salt, seed=args.seed)
    itp, _ = _martini_files(args)
    top = m.save(args.output, martini_itp=itp)
    water = ", ".join(f"{c} {n}" for n, c in m.solvent)
    print(
        f"wrote {top} ({len(m.molecules)} molecules, {m.nbeads} beads"
        f"{'; ' + water if water else ''}) and cg.gro; it includes {_where(itp)}"
    )
    if m.go:
        files = "topol/go_atomtypes.itp and topol/go_nbparams.itp"
        if m.go.contact_map:
            rows = sum(1 for line in m.go.contact_map.splitlines() if line.startswith("R "))
            files += f", the {rows} residue pairs it read in go_contacts.out"
        print(f"  Go model: {len(m.go.pairs)} wells over {m.go.sites} virtual sites, in {files}")
    return 0


def _parameterize(args) -> int:
    import boonza
    from boonza import viparr

    if args.xml:
        if args.forcefields:
            raise SystemExit(
                "give viparr force fields (-f/-m/-a) or OpenMM XML files (-x), not both"
            )
        cons = None if args.without_constraints else "hbonds"
        s = boonza.parameterize_openmm(_load(args.input), args.xml, constraints=cons)
        boonza.save(s, args.output)
        tables = ", ".join(f"{n} {len(s.table(n))}" for n in s.table_names)
        print(f"wrote {args.output}: {s.natoms} atoms; {tables}")
        return 0
    ffs = []
    for kind, name in args.forcefields:
        if kind == "f":
            ffs.append(viparr.load_forcefield(name, args.ffpath))
        elif not ffs:
            raise SystemExit(f"-{kind} {name}: give a force field with -f before patching it")
        else:
            ffs[-1] = viparr.merge_forcefields(ffs[-1], name, append_only=kind == "a",
                                               path=args.ffpath)  # fmt: skip
    system = _load(args.input)
    if args.openff and args.mmff:
        raise SystemExit("--openff or --mmff: a ligand has one force field")
    if args.openff or args.mmff:
        from boonza import gaff, mmff, openff

        flag = "--openff" if args.openff else "--mmff"
        if args.gaff2 or args.parent or args.draw or args.pdf or args.pseudopeptide != "off":
            raise SystemExit(f"{flag} is for free ligands: --gaff2, --parent, --draw, "
                             "--pseudopeptide and --pdf go with GAFF2, not with it")  # fmt: skip
        if args.mmff and args.charge_model != "auto":
            raise SystemExit("--charge-model goes with --openff: MMFF94 has its own charges")
        charges = {}
        for item in args.charge:
            res, _, q = item.partition("=")
            if not res or not q.lstrip("+-").isdigit():
                raise SystemExit(f"--charge {item}: give RESNAME=CHARGE, e.g. LIG=-1")
            charges[res] = int(q)
        if args.mmff:
            patch = mmff.mmff_patch(system, ffs, ligandff=args.mmff, charges=charges)
        else:
            patch = openff.openff_patch(system, ffs, ligandff=args.openff, charges=charges,
                                        charge_model=args.charge_model)  # fmt: skip
        if args.save_patch:
            viparr.write_forcefield(patch, args.save_patch)
        names = ", ".join(t.name for t in patch.templates) or "none needed"
        print(f"{openff.describe_ff(patch.ligandff)} templates ({patch.charge_model} charges): "
              f"{names}")  # fmt: skip
        if ffs:
            host = gaff.host_index(ffs)
            ffs[host] = viparr.merge_forcefields(ffs[host], patch)
        else:
            ffs = [patch]
    elif args.gaff2:
        from boonza import gaff

        charges = {}
        for item in args.charge:
            res, _, q = item.partition("=")
            if not res or not q.lstrip("+-").isdigit():
                raise SystemExit(f"--charge {item}: give RESNAME=CHARGE, e.g. LIG=-1")
            charges[res] = int(q)
        parents = {}
        for item in args.parent:
            res, _, parent = item.partition("=")
            if not res or not parent:
                raise SystemExit(f"--parent {item}: give RESNAME=PARENT, e.g. MSE=MET")
            parents[res] = parent
        if args.pdf and args.pseudopeptide == "off":
            raise SystemExit("--pdf draws what --pseudopeptide matched: give that too")
        patch = gaff.gaff2_patch(system, ffs, charges=charges, parents=parents,
                                 protein_extent=args.protein_extent, draw=args.draw,
                                 pseudopeptide=args.pseudopeptide, pdf=args.pdf)  # fmt: skip
        if args.save_patch:
            viparr.write_forcefield(patch, args.save_patch)
        names = ", ".join(t.name for t in patch.templates) or "none needed"
        print(f"GAFF2 templates: {names}")
        for p in patch.parents:
            print(f"  {p['residue']} ({p['chain']}): parent {p['parent']} ({p['source']}); "
                  f"{p['protein_heavy_atoms']} of {p['heavy_atoms']} heavy atoms keep "
                  "protein types")  # fmt: skip
        for line in gaff.describe_units(patch):
            print(f"  {line}")
        if args.pdf and not any(str(d).endswith(".pdf") for d in patch.drawings):
            print(f"  no {args.pdf}: no ligand residue has an amino acid in it")
        if ffs:  # onto the protein force field, wherever it is listed
            host = gaff.host_index(ffs)
            ffs[host] = viparr.merge_forcefields(ffs[host], patch)
        else:
            ffs = [patch]
    elif (args.charge or args.parent or args.save_patch or args.draw or args.pdf
          or args.pseudopeptide != "off"):  # fmt: skip
        raise SystemExit("--charge, --parent, --save-patch, --draw, --pseudopeptide and --pdf "
                         "go with --gaff2 (--charge, --save-patch: --openff and --mmff "
                         "too)")  # fmt: skip
    s = viparr.parameterize(system, ffs, rename_atoms=args.rename_atoms,
                            rename_residues=args.rename_residues,
                            fix_masses=not args.without_fix_masses, fatal=not args.non_fatal,
                            cmap_chirality=not args.viparr_cmap,
                            reorder_ids=not args.keep_ids,
                            constraints=not args.without_constraints)  # fmt: skip
    boonza.save(s, args.output)
    tables = ", ".join(f"{n} {len(s.table(n))}" for n in s.table_names)
    print(f"wrote {args.output}: {s.natoms} atoms; {tables}")
    return 0


def _is_mae(path) -> bool:
    from boonza.io import _format

    return _format(path, None) in (".mae", ".cms")


def _view(args) -> int:
    from pathlib import Path

    import boonza
    from boonza import viewer
    from boonza.trajectory import is_trajectory

    if args.script and not os.path.isfile(args.script):
        raise ValueError(f"--script: no file {args.script}")
    # a PDB ID that is not a file here: its mmCIF, downloaded into this folder
    paths = [str(viewer.fetch_pdb(p)) if not os.path.exists(p) and viewer.is_pdb_id(p) else p
             for p in args.paths]  # fmt: skip
    # density maps (.dx, .mrc, .cube) are drawn over whatever else is opened: they are set aside
    # here, so a structure and its trajectory are still read as that
    from .viewer.maps import extent_of_files, is_map, load_maps

    around = extent_of_files(paths) if any(p.lower().endswith(".mtz") for p in paths) else None
    maps = [m for p in paths if os.path.isfile(p) and is_map(p) for m in load_maps(p, around)]
    paths = [p for p in paths if not (os.path.isfile(p) and is_map(p))]
    if not paths:  # an empty view: build molecules, or open and fetch structures from it
        if args.coordinates or args.selection or args.center or args.fit:
            raise ValueError("-c, -s, --center and --fit go with a structure")
        if args.script:
            raise ValueError("--script goes with a structure")
        empty = viewer.Viewer([], title=" + ".join(m.name for m in maps))
        empty.maps = maps
        viewer.serve(empty, host=args.host, port=args.port,
                     open_browser=not args.no_browser)  # fmt: skip
        return 0
    single = len(paths) == 1 and not os.path.isdir(paths[0]) and not paths[0].endswith(".bview")
    if len(paths) == 2 and is_trajectory(paths[1]) and not os.path.isdir(paths[0]):
        single = True
    flags = args.coordinates or args.selection or args.center or args.glue or args.ligand
    # --fit alone also goes with several models: each is superposed onto the first
    several_fit = args.fit if not flags else None
    flags = flags or args.fit
    if single and paths[0].lower().endswith(".sdf") and not flags:
        # an SDF of several molecules is a series (a table of its fields), as it is
        # when opened from the page; one molecule is a structure like any other
        what = viewer.from_paths(paths)
        single = not what.models[0].group.startswith("series")
    elif single and len(paths) == 1 and (not flags or several_fit) and _is_mae(paths[0]):
        # an MAE of several structures (poses, a library) is a model for each;
        # one structure, of however many cts, is a structure like any other
        what = viewer.from_paths(paths)
        single = len(what.models) == 1
    if not single:
        # a trajectory among several files: --center, --glue, --fit and --no-whole are how
        # its frames are read, and --fit then also puts the other models onto the first
        moving = any(is_trajectory(p) for p in paths)
        if moving and not (args.coordinates or args.selection or args.ligand):
            several_fit, flags = args.fit, None
        if flags and not several_fit:
            raise ValueError("-c, -s, --ligand, --center and --glue go with one structure "
                             "(and trajectory); --fit alone also with several models, and "
                             "--center and --glue with a trajectory among them")  # fmt: skip
        if not (paths[0].lower().endswith(".sdf") or _is_mae(paths[0])) or len(paths) > 1:
            frames = {"whole": False if args.no_whole else None, "center": args.center,
                      "glue": args.glue, "fit": args.fit} if moving else None  # fmt: skip
            what = viewer.from_paths(paths, merge=args.merge, fit=args.merge_fit,
                                     cg_frames=args.cg_frames, frames=frames,
                                     scaffold=args.merge_scaffold or None)  # fmt: skip
        if several_fit:
            what.fit_models(several_fit)
    else:
        structure, trajectory = paths[0], paths[1] if len(paths) == 2 else None
        if args.coordinates:
            system = boonza.load(structure, coordinates=args.coordinates)
        else:
            system = _load(structure)
        traj = boonza.open_trajectory(trajectory, system) if trajectory else None
        title = " + ".join(os.path.basename(x) for x in (structure, trajectory) if x)
        what = viewer.Session(system, traj, atoms=args.selection,
                              whole=False if args.no_whole else None, center=args.center,
                              glue=args.glue, fit=args.fit, ligand=args.ligand,
                              title=title)  # fmt: skip
        what.path = Path(structure)
    if maps:
        if not isinstance(what, viewer.Viewer):  # one structure: a view of it, to hold them
            session = what
            what = viewer.Viewer([viewer.Model(session.title or "model", lambda: session)],
                                 title=session.title)  # fmt: skip
        what.maps += maps
    viewer.serve(what, host=args.host, port=args.port, open_browser=not args.no_browser,
                 script=args.script)  # fmt: skip
    return 0


def _parser() -> argparse.ArgumentParser:
    from .martini.go import GO_EPS, GO_LOW, GO_RES_DIST, GO_UP

    p = argparse.ArgumentParser(prog="boonza", description="Molecular system tools.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("md", help="prepare and run OpenMM MD, restartable (boonza md --help)")
    sub.add_parser("swim", help="ligands swimming around a protein, many simulations "
                   "(boonza swim --help)")  # fmt: skip
    sub.add_parser("ctmd", help="rank docked poses by the reversible work it takes to break "
                   "them, with well-tempered metadynamics (boonza ctmd --help)")  # fmt: skip
    sub.add_parser("fep", help="relative binding free energies: boonza fep prep, run, "
                   "result (boonza fep prep --help)")  # fmt: skip
    sub.add_parser("pockets", help="fpocket on coarse-grained proteins, one structure or a "
                   "trajectory (boonza pockets --help)")  # fmt: skip
    sub.add_parser("cavity", help="cavities on coarse-grained proteins (a SiteMap-style "
                   "grid), one structure or a trajectory (boonza cavity --help)")  # fmt: skip

    q = sub.add_parser("view", help="look at a structure or trajectory in the browser, "
                       "all-atom or coarse-grained")  # fmt: skip
    q.add_argument("paths", nargs="*", help="none (an empty view, to build molecules or "
                   "open files in), a structure (a topology with -c) or a PDB ID "
                   "(downloaded from RCSB into this folder) and optionally its trajectory "
                   "(DCD, XTC, TRR, NetCDF, DTR/STK); or several structures, a trajectory after "
                   "the one it is of; or the output "
                   "folder of boonza modes, triage, cavity or fep (the receptor and the "
                   "ligands' results), "
                   "or any folder with a view.json; and with any of them, density maps "
                   "(.dx, e.g. the density.dx of boonza sites; .mrc, .map, .ccp4; .cube; .mtz), "
                   "drawn as a surface at a level set in the page")  # fmt: skip
    q.add_argument("-c", "--coordinates", help="coordinates for a topology (.top, .psf, "
                   "prmtop), e.g. a .gro; a Martini .top gives bead sizes")  # fmt: skip
    q.add_argument("-s", "--selection", help="view only these atoms (e.g. 'not water' for "
                   "large solvated runs)")  # fmt: skip
    q.add_argument("--merge", action="store_true",
                   help="the output folder of boonza triage as one model holding every "
                        "run's ligand, rather than a model a run: the only way to look "
                        "at a thousand of them at once, and each ligand carries what its "
                        "run did, so the set can be narrowed by it with a slider")  # fmt: skip
    q.add_argument("--merge-fit", default="",
                   help="--merge: the atoms every run is superposed on (default: the "
                        "protein's alpha carbons).  Give the domain on a protein of "
                        "several: the whole chain fits the domains against each other "
                        "and the one holding the ligand lands somewhere different for "
                        "every run, which looks like scattered ligands")  # fmt: skip
    q.add_argument("--merge-scaffold", default="",
                   help="--merge: the protein to show the ligands on, an apo structure "
                        "say (default: the first run's own).  Predictions of a protein "
                        "of several domains disagree over the whole chain however well "
                        "the domain fits, so the first one is otherwise arbitrary")  # fmt: skip
    q.add_argument("--cg-frames", dest="cg_frames", action="store_true",
                   help="a boonza cavity folder: show each pocket's coarse-grained protein "
                        "and probe molecules in the MD frame of its medoid site from the "
                        "start (they are always listed, off until ticked; right-clicking "
                        "a pocket offers its own)")  # fmt: skip
    q.add_argument("--ligand", help="the atoms the pocket, contacts and Minimize are "
                   "about (default: whatever is not protein, nucleic, water, ions or "
                   "lipid).  A modified residue of a chain is protein to nobody and "
                   "becomes the ligand on its own: name the real one, e.g. 'chain "
                   "P'")  # fmt: skip
    q.add_argument("--center", help="wrap the box around these atoms; a slab or a "
                   "membrane (many molecules) is put in the middle of the box, every "
                   "molecule whole and wrapped around it")  # fmt: skip
    q.add_argument("--glue", help="keep the molecules touching these atoms together "
                   "across the box, however the frame wrapped them (e.g. 'protein'): "
                   "they move to the periodic images that bring them jointly "
                   "closest")  # fmt: skip
    q.add_argument("--fit", help="superpose every frame onto the first on these atoms; "
                   "with several models (an MAE of many structures, several files), "
                   "every model onto the first (onto its first frame, if it has a "
                   "trajectory, whose frames are fitted too)")  # fmt: skip
    q.add_argument("--no-whole", action="store_true", help="leave molecules split across "
                   "the box")  # fmt: skip
    q.add_argument("--port", type=int, help="default: 8765, or the next free one if it is in "
                   "use; 0 picks any free port")  # fmt: skip
    q.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve other machines")
    q.add_argument("--script", help="a file of Python console lines, run when the page has "
                   "loaded the models: view.show('resname DG', style='spheres'), "
                   "view.color(...), view.hide(...), view.center(...), and anything else "
                   "the console takes (model0, m, boonza, np)")  # fmt: skip
    q.add_argument("--no-browser", action="store_true", help="do not open a browser (on a "
                   "cluster, tunnel the port instead)")  # fmt: skip
    q.set_defaults(run=_view)

    q = sub.add_parser("info", help="summarize a structure or trajectory file")
    q.add_argument("file")
    q.set_defaults(run=_info)

    q = sub.add_parser("convert", help="convert between formats, optionally a selection")
    q.add_argument("input")
    q.add_argument("output")
    q.add_argument("-s", "--selection", help="atoms to keep")
    q.add_argument("--structure-only", action="store_true", help="skip force-field tables")
    q.set_defaults(run=_convert)

    q = sub.add_parser("solute", help="a copy of a run without its water and ions, which "
                                      "the analysis never reads")  # fmt: skip
    q.add_argument("system", nargs="?", help="the run's structure (with --traj)")
    q.add_argument("--traj", nargs="+", help="trajectories of that system")
    q.add_argument("--workdir", nargs="+",
                   help="run directories instead, each with solvated.dms and "
                        "trajectory.dcd; probes.json and the settings are copied over")  # fmt: skip
    q.add_argument("-o", "--out", required=True, help="directory to write (one per run)")
    q.add_argument("--keep", help="what to keep instead of 'everything but the solvent'")
    q.add_argument("--dry-run", dest="dry_run", action="store_true",
                   help="say what would be kept and dropped, and write nothing")  # fmt: skip
    q.set_defaults(run=_solute)

    q = sub.add_parser("select", help="print the atom indices of a selection")
    q.add_argument("file")
    q.add_argument("selection")
    q.set_defaults(run=_select)

    q = sub.add_parser("validate", help="check for likely errors")
    q.add_argument("file")
    q.add_argument("--strict", action="store_true", help="also run simulation-readiness checks")
    q.add_argument("--max-ring", type=int, default=10, help="largest ring checked for knots")
    q.set_defaults(run=_validate)

    q = sub.add_parser("knots", help="find bonds passing through rings")
    q.add_argument("file")
    q.add_argument("--max-cycle", type=int, default=10)
    q.add_argument("-s", "--selection", default="all")
    q.add_argument("--ignore-excluded", action="store_true",
                   help="skip knots whose atoms are excluded from the ring")  # fmt: skip
    q.set_defaults(run=_knots)

    q = sub.add_parser("diff", help="compare two systems, force fields included")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--rtol", type=float, default=1e-6)
    q.add_argument("--no-positions", action="store_true", help="ignore coordinates and cell")
    q.add_argument(
        "--canonical",
        action="store_true",
        help="compare force fields made by different programs (energy-equivalent forms)",
    )
    q.set_defaults(run=_diff)

    q = sub.add_parser("describe", help="force-field parameters of selected atoms")
    q.add_argument("file")
    q.add_argument("selection")
    q.add_argument("--terms", choices=("any", "all"), default="any")
    q.add_argument("--pairs", action="store_true", help="list pairs even for large selections")
    q.set_defaults(run=_describe)

    q = sub.add_parser("dssp", help="secondary structure per chain")
    q.add_argument("file")
    q.add_argument("--simplified", action="store_true", help="H/E/C alphabet")
    q.set_defaults(run=_dssp)

    q = sub.add_parser("phipsi", help="backbone phi/psi/omega per residue (degrees)")
    q.add_argument("file")
    q.set_defaults(run=_phipsi)

    q = sub.add_parser("kinase", help="the state of a protein kinase: DFGin/out/inter, "
                                      "Modi-Dunbrack cluster, C-helix")  # fmt: skip
    q.add_argument("files", nargs="+", help="structures, one row per kinase domain")
    q.add_argument("--chain", help="only this chain (default: every chain with a kinase domain)")
    q.add_argument("--lys", type=int, help="residue number of the β3 Lys, if not found")
    q.add_argument("--glu", type=int, help="residue number of the αC Glu, if not found")
    q.add_argument("--dfg", type=int, help="residue number of the DFG Asp, if not found")
    q.add_argument("--json", action="store_true", help="every measured value, as JSON")
    q.set_defaults(run=_kinase)

    from .symmetry import DEFAULT_FIT, DEFAULT_LIGAND

    q = sub.add_parser("rmsd", help="symmetry-corrected ligand RMSD after fitting proteins")
    q.add_argument("mobile", help="docked or simulated structure")
    q.add_argument("reference", help="reference (e.g. crystal) structure")
    q.add_argument("--mobsel", default=DEFAULT_FIT, help="atoms fitted in mobile")
    q.add_argument("--refsel", default=None,
                   help="atoms fitted in reference (default: --mobsel)")  # fmt: skip
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel", default=DEFAULT_LIGAND,
                   help="ligand atoms")  # fmt: skip
    q.add_argument("--ref-ligandsel", default=None,
                   help="reference ligand (default: --ligand)")  # fmt: skip
    q.add_argument("--align", choices=("order", "sequence", "none"), default="order",
                   help="pair fit atoms in order, by sequence alignment, or no fit")  # fmt: skip
    q.add_argument("--traj", help="trajectory of the mobile system (DCD/XTC): one RMSD per frame")
    q.set_defaults(run=_rmsd)

    q = sub.add_parser("summarize", help="plain-text summary of a structure (for people and AI)")
    q.add_argument("file")
    q.add_argument("--focus", help="selection to describe in detail")
    q.add_argument("--cutoff", type=float, default=4.0, help="contact distance (A)")
    q.add_argument("--max-items", type=int, default=20, help="longest list printed")
    q.add_argument("--json", action="store_true", help="print the summary as JSON")
    q.set_defaults(run=_summarize)

    q = sub.add_parser("build", help="3D structure from a SMILES string or a peptide sequence")
    what = q.add_mutually_exclusive_group(required=True)
    what.add_argument("--smiles", help="molecule as SMILES")
    what.add_argument("--sequence", help="peptide as one-letter sequence")
    q.add_argument("-o", "--output", required=True, help="output file (.sdf, .pdb, .dms, ...)")
    q.add_argument("--conformation", default="helix",
                   help="peptide: helix, sheet, extended or polyproline")  # fmt: skip
    q.add_argument("--name", default="LIG", help="SMILES: residue name")
    q.add_argument("--conformers", type=int, default=1, help="SMILES: conformers to try")
    q.add_argument("--seed", type=int, default=42, help="random seed for the embedding")
    q.add_argument("--no-optimize", action="store_true", help="skip the MMFF minimization")
    q.set_defaults(run=_build)

    q = sub.add_parser("draw", help="a picture of molecules from SMILES (PNG or SVG)")
    q.add_argument("smiles", nargs="*", help="SMILES to draw, or files of them (as --input)")
    q.add_argument("-o", "--output", required=True, help="output file (.png or .svg)")
    q.add_argument("--input", help="file of SMILES, one per line, each with an optional name")
    q.add_argument("--columns", type=int, default=4, help="molecules across (default: 4)")
    q.add_argument(
        "--rows",
        type=int,
        help="molecules down; more than one page's worth go to NAME-2, NAME-3, ...",
    )
    q.add_argument("--size", type=int, nargs=2, default=[300, 250], metavar=("W", "H"),
                   help="pixels per molecule (default: 300 250)")  # fmt: skip
    q.add_argument("--mcs", action="store_true",
                   help="find the largest scaffold they share and mark it")  # fmt: skip
    q.add_argument("--highlight", metavar="SMARTS", help="mark this instead of the MCS")
    q.add_argument("--align", action="store_true",
                   help="draw every molecule with the core the same way up")  # fmt: skip
    q.add_argument("--no-labels", action="store_true", help="no names under the molecules")
    q.set_defaults(run=_draw)

    q = sub.add_parser("backmap", help="coarse-grained beads back to an all-atom structure "
                       "(SIRAH; Martini is not turned back yet)")  # fmt: skip
    q.add_argument("cg", help="the coarse-grained system (a SIRAH run's sirah/cg.dms)")
    q.add_argument("--model", default="auto", choices=("auto", "sirah", "martini"),
                   help="which model the beads are (default: read from their names)")  # fmt: skip
    q.add_argument("output", help="all-atom structure to write (.mae, .dms, .pdb); with "
                   "several frames, one file a frame: NAME_00010.mae")  # fmt: skip
    q.add_argument("-c", "--coordinates", help="the run's trajectory, to take frames from "
                   "(default: the positions in the coarse-grained file)")  # fmt: skip
    q.add_argument("--frame", type=int, action="append", metavar="N",
                   help="frame to turn back, from 0; negative from the end; repeat for "
                   "several (default: the last)")  # fmt: skip
    q.add_argument("-r", "--reference", help="the all-atom structure the run was built from: "
                   "its residues are laid on the beads, so names, protonation states, ligands "
                   "and caps are its own. Without it (SIRAH) proteins and DNA are built from "
                   "the bead names, with default protonation states")  # fmt: skip
    q.add_argument(
        "--no-minimize",
        action="store_true",
        help="only lay the residues on their beads as rigid bodies",
    )
    q.add_argument("--restraint", type=float, default=50.0, metavar="K",
                   help="springs holding the mapped atoms to their beads while minimizing, "
                   "kcal/mol/A^2 (default 50)")  # fmt: skip
    q.add_argument("--probe-side-chain-only", action="store_true",
                   help="keep the side chain of a single-amino-acid swim probe alone: it is "
                   "laid on its beads whole, then its caps and backbone are dropped and a "
                   "hydrogen takes the place of CA. A ring is kept whole, so proline comes "
                   "out pyrrolidine; the side chain keeps its own charge, only the cut being "
                   "neutral. A dipeptide probe is left as it is. What is left is "
                   "parameterized with GAFF2 (AmberTools) (SIRAH)")  # fmt: skip
    q.set_defaults(run=_backmap)

    q = sub.add_parser("martinize", help="Martini beads and topology for proteins, as martinize2")
    q.add_argument("input", help="all-atom structure (hydrogens, if present, set protonation)")
    q.add_argument(
        "output", help="directory for topol.top, cg.gro and topol/, the files the topology includes"
    )
    q.add_argument("--model", default="martini3", choices=("martini3", "martini2"),
                   help="which Martini to build (default martini3)")  # fmt: skip
    q.add_argument("--selection", default="protein", help="atoms to coarse-grain")
    q.add_argument("--ss", help="DSSP codes, one per residue (default: boonza's DSSP)")
    q.add_argument("--elastic", action="store_true", help="add an elastic network (-elastic)")
    q.add_argument("--elastic-fc", type=float, default=700.0, help="kJ/mol/nm^2 (-ef)")
    q.add_argument("--elastic-lower", type=float, default=0.0, help="A (-el, in nm there)")
    q.add_argument("--elastic-upper", type=float, default=9.0, help="A (-eu, in nm there)")
    q.add_argument("--elastic-decay", type=float, default=0.0, help="-ea")
    q.add_argument("--elastic-power", type=float, default=0.0, help="-ep")
    q.add_argument("--elastic-min-fc", type=float, default=0.0, help="-em")
    q.add_argument("--res-min-dist", type=int, help="-ermd (default 2)")
    q.add_argument("--go", action="store_true",
                   help="hold the fold with native contacts instead of an elastic network "
                        "(-go), working the contacts out from the structure: the RCSU/OV "
                        "contact map, written beside the topology as go_contacts.out.  Every "
                        "contact becomes a Lennard-Jones well between virtual sites, so a "
                        "contact can break and come back where a rubber band cannot.  "
                        "--elastic as well writes both, as martinize2 allows; boonza md asks "
                        "for one or the other (--structure-bias)")  # fmt: skip
    q.add_argument("--go-map", metavar="FILE",
                   help="build the Go model from this contact map instead of working one "
                        "out: the 18-column file the RCSU program or the Martini "
                        "contact-map server writes for this structure, or one boonza wrote "
                        "earlier.  Implies --go")  # fmt: skip
    q.add_argument("--go-eps", type=float, default=GO_EPS,
                   help=f"how deep a well is, kJ/mol (-go-eps, default {GO_EPS})")  # fmt: skip
    q.add_argument("--go-low", type=float, default=GO_LOW,
                   help=f"nm, under which a pair is the bonded terms' business "
                        f"(-go-low, default {GO_LOW})")  # fmt: skip
    q.add_argument("--go-up", type=float, default=GO_UP,
                   help=f"nm, beyond which a pair is not touching "
                        f"(-go-up, default {GO_UP})")  # fmt: skip
    q.add_argument("--go-res-dist", type=int, default=GO_RES_DIST,
                   help=f"residues apart along the chain a pair has to be "
                        f"(-go-res-dist, default {GO_RES_DIST})")  # fmt: skip
    q.add_argument("--cys", default="auto", help="auto, none, or an S-S distance in A")
    q.add_argument("--trust-connectivity", dest="trust_connectivity", action="store_true",
                   help="the structure's bonds are authored and complete (a .mae or .dms from "
                        "a predictor or a builder): do not read a close contact between two "
                        "chains as a bond.  Not for a file whose bonds were guessed, such as "
                        "a PDB")  # fmt: skip
    q.add_argument("--neutral-termini", action="store_true")
    q.add_argument("--no-scfix", action="store_true", help="no side-chain corrections")
    q.add_argument("--extdih", action="store_true", help="dihedrals for extended regions (-ed)")
    q.add_argument("--cofactors", action="store_true",
                   help="hold what Martini has no residue for -- a structural zinc, an ADP, a "
                        "heme -- as inert beads: one uncharged apolar bead per heavy atom, "
                        "banded in place, there to stop probes entering the room it takes and "
                        "to claim nothing else.  Honest while the cofactor is buried, which is "
                        "checked")  # fmt: skip
    q.add_argument("--solvate", action="store_true", help="add Martini water and NaCl")
    q.add_argument("--padding", type=float, default=10.0, help="water beyond the protein (A)")
    q.add_argument("--salt", type=float, default=0.15, help="NaCl (mol/L), after neutralizing")
    q.add_argument("--seed", type=int, default=0, help="which waters become ions")
    q.add_argument("--martini-itp", default=None,
                   help="the Martini parameter file topol.top includes "
                        "(default: the Martini 3 file boonza carries)")  # fmt: skip
    q.set_defaults(run=_martinize)

    q = sub.add_parser("parameterize", help="apply viparr force fields (first match wins)")
    q.add_argument("input", help="structure with bonds and hydrogens")
    q.add_argument("output", help="output file (.dms keeps the force field)")
    q.add_argument(
        "-f",
        "--ff",
        dest="forcefields",
        action="append",
        default=[],
        type=lambda v: ("f", v),
        help="force field name or directory, in priority order",
    )
    q.add_argument(
        "-m",
        "--merge",
        dest="forcefields",
        action="append",
        type=lambda v: ("m", v),
        help="patch the previous -f force field (replaces templates and types)",
    )
    q.add_argument(
        "-a",
        "--append",
        dest="forcefields",
        action="append",
        type=lambda v: ("a", v),
        help="like -m, but refuse to replace anything",
    )
    q.add_argument(
        "-x",
        "--xml",
        action="append",
        default=[],
        help="OpenMM force field XML file (e.g. amber19-all.xml), instead of -f",
    )
    q.add_argument("--ffpath", help="directories of named force fields (default $VIPARR_FFPATH)")
    q.add_argument("--rename-atoms", action="store_true", help="copy atom names from templates")
    q.add_argument(
        "--rename-residues", action="store_true", help="copy residue names from templates"
    )
    q.add_argument(
        "--without-fix-masses",
        action="store_true",
        help="keep per-type masses (default: median mass per element, as viparr)",
    )
    q.add_argument("--non-fatal", action="store_true", help="warn about missing parameters")
    q.add_argument(
        "--viparr-cmap", action="store_true", help="give D residues the L CMAP grid, as viparr does"
    )
    q.add_argument(
        "--keep-ids",
        action="store_true",
        help="append pseudos after all atoms (viparr's default order)",
    )
    q.add_argument(
        "--without-constraints",
        action="store_true",
        help="no constraint_ahN/constraint_hoh tables (viparr adds them)",
    )
    q.add_argument(
        "--gaff2",
        action="store_true",
        help="GAFF2/AM1-BCC templates (AmberTools) for what the force fields cannot "
        "match, ligands and covalent adducts included, merged onto the first -f",
    )
    q.add_argument(
        "--openff",
        nargs="?",
        const="openff-2.2.1",
        metavar="NAME",
        help="OpenFF templates (through openmmforcefields) for the free ligands the force "
        "fields cannot match, where --gaff2 would make GAFF2's: openff-2.2.1 (Sage) "
        "unless another is named",
    )
    q.add_argument(
        "--mmff",
        nargs="?",
        const="mmff94",
        choices=("mmff94", "mmff94s"),
        metavar="NAME",
        help="MMFF94 templates (RDKit alone, no AmberTools) for the free ligands the force "
        "fields cannot match: mmff94 unless mmff94s is named.  The ligand's own energy is "
        "MMFF94's exactly; with a protein force field, how the two meet is boonza's own "
        "rule (see the ligands guide)",
    )
    q.add_argument(
        "--charge-model",
        choices=("auto", "am1bcc", "nagl"),
        default="auto",
        help="--openff: where partial charges come from. auto: what the force field "
        "specifies (NAGL for openff-2.3.0, AM1-BCC before it); nagl: openff-nagl's graph "
        "network; am1bcc: AmberTools",
    )
    q.add_argument(
        "--charge",
        action="append",
        default=[],
        metavar="RES=Q",
        help="formal charge of a residue for --gaff2 or --openff, where the input has none "
        "(--mmff takes the formal charges on the atoms, and this can only confirm them)",
    )
    q.add_argument(
        "--parent",
        action="append",
        default=[],
        metavar="RES=PARENT",
        help="the standard residue a modified residue comes from, e.g. MSE=MET (--gaff2)",
    )
    q.add_argument("--save-patch", metavar="DIR", help="write the --gaff2 templates as a viparr ff")
    q.add_argument(
        "--protein-extent",
        choices=("matched", "cb"),
        default="matched",
        help="amino acids with GAFF2 atoms keep protein types as far as they match "
        "(matched) or on the backbone and CB only (cb)",
    )
    q.add_argument("--draw", metavar="DIR", help="2D drawings of covalent adducts (PNG)")
    q.add_argument(
        "--pseudopeptide",
        nargs="?",
        const="protein",
        default="off",
        choices=("off", "protein", "types"),
        help="a ligand that is part peptide (--gaff2): the amino acids inside it take the "
        "protein force field (types, bonded terms, CMAP), the rest GAFF2.  protein (the "
        "bare flag): the protein's charges too, the remainder spread over the GAFF2 "
        "atoms; types: AM1-BCC charges on every atom",
    )
    q.add_argument(
        "--pdf",
        metavar="FILE",
        help="with --pseudopeptide: the ligand drawn in 2D on a transparent page, the "
        "atoms with protein parameters on yellow (a second ligand goes to FILE-2.pdf)",
    )
    q.set_defaults(run=_parameterize)  # fmt: skip

    q = sub.add_parser("drmsd", help="pocket-ligand distance RMSD, symmetry-corrected")
    q.add_argument("system", help="structure (topology of --traj)")
    q.add_argument("--traj", help="trajectory (DCD/XTC): one dRMSD per frame")
    q.add_argument("--reference", help="reference structure (default: first frame)")
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel", default=DEFAULT_LIGAND,
                   help="ligand atoms")  # fmt: skip
    q.add_argument("--ref-ligandsel", default=None,
                   help="reference ligand (default: --ligand)")  # fmt: skip
    q.add_argument("--proteinsel", default="protein and name CA", help="pocket candidates")
    q.add_argument("--cutoff", type=float, default=8.0, help="pocket cutoff (A)")
    q.add_argument("--no-symmetry", action="store_true", help="pair ligand atoms in order")
    q.add_argument("--no-pbc", action="store_true", help="ignore periodic boxes")
    q.set_defaults(run=_drmsd)

    q = sub.add_parser("poses", help="representative frames: which pose, and how much of the run")
    q.add_argument("system", nargs="?", help="structure (topology of --traj)")
    q.add_argument("--traj", help="trajectory (DCD/XTC)")
    q.add_argument("--structures", nargs="+", default=[],
                   help="separate structure files instead: what docking and structure "
                        "prediction write. Their heavy atoms are paired by name, so files "
                        "that differ in hydrogens or atom order still compare")  # fmt: skip
    q.add_argument("--reference", help="structure the pocket comes from "
                   "(default: the frame whose ligand touches the most protein)")  # fmt: skip
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel", default=DEFAULT_LIGAND,
                   help="ligand atoms")  # fmt: skip
    q.add_argument("--proteinsel", default="protein and name CA", help="pocket candidates")
    q.add_argument("--pocket-cutoff", type=float, default=8.0, help="pocket cutoff (A)")
    q.add_argument("--pocketsel", default=None,
                   help="the pocket atoms themselves; --proteinsel, --pocket-cutoff and the "
                        "reference then decide nothing")  # fmt: skip
    q.add_argument("--cutoff", type=float, default=1.5, help="one pose, in dRMSD (A)")
    q.add_argument("--min-population", type=float, default=0.02,
                   help="share of frames a pose must hold to be listed")  # fmt: skip
    q.add_argument("--stride", type=int, default=1, help="use every nth frame")
    q.add_argument("--no-settle", action="store_true",
                   help="group the whole run, including the frames before the ligand arrived. "
                        "Settling trims those by how much protein the ligand touches, which "
                        "says when it arrived and not which pose it took")  # fmt: skip
    q.add_argument("--no-symmetry", action="store_true", help="pair ligand atoms in order")
    q.add_argument("--no-pbc", action="store_true", help="ignore periodic boxes")
    q.add_argument("-o", "--out", help="write the representative structures here")
    q.add_argument("--format", default="dms", help="structure format to write (default: dms)")
    q.set_defaults(run=_poses)

    q = sub.add_parser("triage", help="measure many runs of one system: which pose each took",
                       description="Measure many runs of one protein and one ligand, started "
                                   "from different poses, for picking the few worth opening. "
                                   "Every run has to be the same system: the fingerprints are "
                                   "compared column by column, and the medoids are fitted on "
                                   "matching backbone atoms.")  # fmt: skip
    q.add_argument("workdir", nargs="+", help="boonza md runs, each with its own solvated.dms")
    q.add_argument("-o", "--out", default="triage", help="where the summary and the "
                   "fingerprints go (default: triage)")  # fmt: skip
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel",
                   default="not (polymer or water or ions) and noh",
                   help="the ligand whose pose is in question")  # fmt: skip
    q.add_argument("--proteinsel", default="protein and noh",
                   help="what the fingerprint measures the ligand against")  # fmt: skip
    q.add_argument("--pocketsel", default="protein and name CA",
                   help="what dRMSD measures it against (BB or GC beads, "
                        "coarse-grained)")  # fmt: skip
    q.add_argument("--pose-cutoff", type=float, default=1.5, help="pose dRMSD cutoff (A)")
    q.add_argument("--no-fingerprint", action="store_true",
                   help="skip the pharmacophore fingerprint, and with it "
                        "'boonza modes'")  # fmt: skip
    q.add_argument("--keep-detached", action="store_true",
                   help="measure runs whose ligand left and stopped them, too")  # fmt: skip
    q.add_argument("--all-frames", action="store_true",
                   help="write each run's first and last frame as well as its pose")  # fmt: skip
    q.add_argument("--format", default="mae",
                   help="structure format to write (default: mae, which keeps bond orders; "
                        "pdb does not, but open-source PyMOL cannot read mae)")  # fmt: skip
    q.set_defaults(run=_triage)

    q = sub.add_parser("modes", help="group triaged runs into binding modes, with a session "
                                     "over one of each")  # fmt: skip
    q.add_argument("triage", help="a folder 'boonza triage' wrote")
    q.add_argument("-o", "--out", help="write modes.csv, the medoids and a session here")
    q.add_argument("--cutoff", type=float, default=0.25,
                   help="cosine distance joining two poses into one mode (default: 0.25); "
                        "check it against the widest pair each mode reports")  # fmt: skip
    q.add_argument("--max-modes", type=int, default=20, help="modes to keep, largest first")
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel",
                   help="the ligand the session shows, and whose pocket (default: the "
                        "one 'boonza triage' was given)")  # fmt: skip
    q.add_argument("--reference",
                   help="fit the medoids onto this structure rather than onto the largest "
                        "mode, e.g. to overlay several ligands' modes")  # fmt: skip
    q.set_defaults(run=_modes)

    from .gbsa import MODELS

    q = sub.add_parser("gbsa", help="MM/GBSA binding energy of a ligand, frame by frame over "
                                    "each run",
                       description="Single-trajectory MM/GBSA: each frame's energy as the "
                                   "complex, the receptor alone and the ligand alone, the water "
                                   "replaced by a Generalized Born model, and the difference "
                                   "is what binding is worth. For ranking poses of one "
                                   "ligand in one protein; not an absolute binding free "
                                   "energy.")  # fmt: skip
    q.add_argument("path", nargs="+",
                   help="boonza md runs (each with solvated.dms and trajectory.dcd), or "
                        "structure files scored as they are")  # fmt: skip
    q.add_argument("-o", "--out", default="gbsa",
                   help="where summary.csv and frames/<run>.csv go (default: gbsa)")  # fmt: skip
    q.add_argument("--traj", help="trajectory of a single structure file (DCD/XTC)")
    q.add_argument("--ligand", "--ligandsel", dest="ligandsel", default=DEFAULT_LIGAND,
                   help="the ligand")  # fmt: skip
    q.add_argument("--receptor", "--receptorsel", dest="receptorsel", default=None,
                   help="the receptor (default: everything else that is not solvent)")  # fmt: skip
    q.add_argument("--keep", help="what counts as solute, instead of 'everything but the "
                                  "water and ions' (e.g. to keep a structural ion)")  # fmt: skip
    q.add_argument("--model", choices=MODELS, default="GBn2",
                   help="the Generalized Born model, by Amber's name (default: GBn2)")  # fmt: skip
    q.add_argument("--salt", type=float, default=0.0,
                   help="Debye screening for this much salt, mol/L (default: none)")  # fmt: skip
    q.add_argument("--stride", type=int, default=1, help="score every nth frame")
    q.add_argument("--platform", help="OpenMM platform (default: CPU, else Reference)")
    q.add_argument("--keep-detached", action="store_true",
                   help="score runs whose ligand left and stopped them, too")  # fmt: skip
    q.set_defaults(run=_gbsa)

    q = sub.add_parser("probes",
                       help="what each probe of a coarse-grained swim touches, "
                            "residue by residue")  # fmt: skip
    q.add_argument(
        "--workdir",
        nargs="+",
        required=True,
        help="runs of a coarse-grained 'boonza swim', each with its probes.json",
    )
    q.add_argument("--probes", nargs="+", metavar="RESNAME",
                   help="the probes' residue names, for a run without probes.json (any "
                        "coarse-grained model, or molecules of your own)")  # fmt: skip
    q.add_argument("--cutoff", type=float, default=6.0, help="contact distance (A)")
    q.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    q.add_argument("--by", choices=("probe", "side-chain"), default="side-chain",
                   help="report per probe, or pooled by side chain (default)")  # fmt: skip
    q.add_argument("--top", type=int, default=6, help="residues listed per probe")
    q.add_argument("--no-pbc", action="store_true", help="ignore the periodic box")
    q.add_argument("-o", "--out", help="write the whole table as CSV")
    q.set_defaults(run=_probes)

    q = sub.add_parser("sites", help="where a ligand goes, pooled over runs and copies")
    q.add_argument("system", nargs="?", help="structure (topology of --traj)")
    q.add_argument("--traj", nargs="+", default=[], help="one or more trajectories of SYSTEM")
    q.add_argument("--workdir", nargs="+", default=[],
                   help="work directories, each read with its own solvated.dms: runs whose "
                        "ligands differ pool as long as the protein does not")  # fmt: skip
    q.add_argument("--reference", help="structure the runs are superposed on (default: the first)")
    q.add_argument(
        "--ligand",
        "--ligandsel",
        dest="ligandsel",
        default=DEFAULT_LIGAND,
        help="ligand atoms, every copy",
    )
    q.add_argument("--fit", "--alignsel", dest="alignsel", default=DEFAULT_ALIGN,
                   help="atoms every frame is superposed on (as boonza view --fit)")  # fmt: skip
    q.add_argument("--glue", dest="gluesel", default=None, metavar="SEL",
                   help="atoms whose molecules are made whole and kept together across "
                        "the box in every frame, before it is fitted (default: those of "
                        "--fit; as boonza view --glue).  A receptor of several chains is "
                        "written with its chains in different periodic images, and a fit on "
                        "those is a fit "
                        "on nothing.  Not done with --no-pbc")  # fmt: skip
    q.add_argument("--receptor", "--receptorsel", dest="receptorsel", default=None,
                   metavar="SEL",
                   help="what a pocket is measured against (default: everything but the "
                        "ligand, water and ions)")  # fmt: skip
    q.add_argument("--spacing", type=float, default=1.0, help="grid spacing (A)")
    q.add_argument("--enrichment", type=float, default=20.0,
                   help="how many times more visited than bulk a site must be")  # fmt: skip
    q.add_argument("--radius", choices=("point", "beads", "sigma", "rmin"), default="sigma",
                   help="what the occupancy map a pocket is cut from is made of: point, the "
                        "molecule as its own centre; beads, every bead as a point; sigma "
                        "(default), every bead as a sphere of half the sigma of its own "
                        "nonbonded term, so the map is the room it took up; rmin, the same "
                        "with half of 2^(1/6) sigma")  # fmt: skip
    q.add_argument("--rank", choices=("occupied", "pocket", "agreement", "burial"),
                   default="occupied",
                   help="order the sites by dwell (the share of the frames something is "
                        "there; the default), by their pocket (how much room, how enclosed), "
                        "by how many copies chose them, or by enclosure alone.  Dwell can "
                        "mislead -- a sticky patch holds something all run without being "
                        "anywhere a ligand fits -- which 'pocket' is there to ask")  # fmt: skip
    q.add_argument("--feature-backbone", action="store_true",
                   help="with --features on a Martini run, also type the BB beads (an amide: "
                        "donor and acceptor), which every probe carries")  # fmt: skip
    q.add_argument("--features", action="store_true",
                   help="also map what each pocket asks for -- donor, acceptor, aromatic, "
                        "greasy -- and where")  # fmt: skip
    q.add_argument("--interval-ns", type=float, default=None,
                   help="ns between frames; with it, rates, residence times and dG")  # fmt: skip
    from .md.config import TEMPERATURE

    q.add_argument("--temperature", type=float, default=None,
                   help=f"K, for dG (default: the runs' own, else "
                        f"{TEMPERATURE:g})")  # fmt: skip
    q.add_argument("--hysteresis", type=float, default=2.0,
                   help="leave a site at this many times the distance it is entered at. "
                        "One boundary counts every recrossing as a departure")  # fmt: skip
    q.add_argument("--buried", type=float, default=None, metavar="SHARE",
                   help="how enclosed a pocket must be, 0 open water to 1 shut in "
                        "(default 0.4): what separates a pocket from a sticky patch")  # fmt: skip
    q.add_argument("--min-volume", dest="min_volume", type=float, default=None, metavar="A3",
                   help="the smallest pocket worth reporting, in cubic angstroms (default "
                        "20, where one a ligand sits in runs to hundreds)")  # fmt: skip
    q.add_argument("--from-ns", dest="from_ns", type=float, default=None, metavar="NS",
                   help="analyse the run from this time on (default: its first frame)")  # fmt: skip
    q.add_argument("--until-ns", dest="until_ns", type=float, default=None, metavar="NS",
                   help="analyse the run only up to this time, to ask what more of it was "
                        "worth: --until-ns 50 on a 200 ns run reads the first quarter and "
                        "nothing else")  # fmt: skip
    q.add_argument("--every-ns", dest="every_ns", type=float, default=None, metavar="NS",
                   help="read one frame this far apart rather than all of them, to ask how "
                        "finely a run has to be read: --every-ns 1 on a run written every "
                        "0.1 reads every tenth frame, and the dwell and the rates are then "
                        "measured against 1 ns")  # fmt: skip
    q.add_argument("--shell", choices=("center", "surface", "none"), default="center",
                   help="what a pocket's near edge is measured from: 2 A from the nearest "
                        "particle's center (default), or clear of its van der Waals surface, "
                        "which is the only way to keep a pocket out of a coarse-grained bead "
                        "-- 2 A from a center is 0.2 A inside a Martini bead.  Off by default: "
                        "over 181 runs it cost ligand coverage (top-1 51 to 48) and "
                        "gained DCA (50 to 54), and took the pocket volume inside the "
                        "protein from 4%% to none.  'none' keeps no near edge at all, a "
                        "protein bead never removing a probe's density: the best of the "
                        "three by coverage (top-1 54) and the worst by DCA (45), because "
                        "pockets merge through a thin wall")  # fmt: skip
    q.add_argument("--holo", default=None, metavar="FILE",
                   help="a structure of the same protein with something bound: its backbone "
                        "is superposed on the run's and each pocket is then scored against "
                        "that ligand (DCA, DCC and the share of it covered)")  # fmt: skip
    q.add_argument("--holo-ligand", dest="holo_ligand", default=None, metavar="SEL",
                   help="what was bound in --holo (default: its largest residue that is "
                        "neither protein, nucleic, solvent nor a buffer salt)")  # fmt: skip
    q.add_argument("--no-pbc", action="store_true", help="ignore periodic boxes")
    q.add_argument("-o", "--out", help="write sites.json here")
    q.set_defaults(run=_sites, needs=("system and --traj", "or --workdir"))
    return p


def main(argv=None) -> int:
    from .openff import OpenFFError

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "md":  # its own parser: settings files, restarts
        from .md.cli import main as md_main

        return md_main(argv[1:])
    if argv and argv[0] == "swim":
        from .md.swim import main as swim_main

        return swim_main(argv[1:])
    if argv and argv[0] == "ctmd":  # its own parser: run and score
        from .ctmd.cli import main as ctmd_main

        return ctmd_main(argv[1:])
    if argv and argv[0] == "fep":
        from .fep.cli import main as fep_main

        return fep_main(argv[1:])
    if argv and argv[0] == "pockets":  # its own parser: run, traj, flags, and fpocket's flags
        from .pockets.cli import main as pockets_main

        return pockets_main(argv[1:])
    if argv and argv[0] in ("cavity", "sitemap"):  # its own parser: traj, structure
        from .cavity.cli import main as cavity_main

        if argv[0] == "sitemap":  # the old name, kept for scripts and jobs
            print("boonza sitemap is now boonza cavity; the old name still works for now",
                  file=sys.stderr)  # fmt: skip
        return cavity_main(argv[1:])
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, FileNotFoundError, NotADirectoryError, OpenFFError) as e:
        print(f"boonza {argv[0]}: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
