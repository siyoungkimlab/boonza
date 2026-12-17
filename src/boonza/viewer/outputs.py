"""Many models in one viewer: files, and the folders boonza's commands write.

    boonza view a.mae b.mae              # one model each
    boonza view MODES_OUT                # boonza modes: a pose per mode, biggest first
    boonza view TRIAGE_OUT               # boonza triage: a pose per run, fitted on the first
    boonza view CAVITY_OUT              # boonza cavity: the protein and its pockets
    boonza view FEP_WORKDIR             # boonza fep: the receptor and the ligands' results

A folder with a ``view.json`` is read from it (see :func:`from_manifest`), and
any pipeline can write one::

    {"title": "...", "align": "name CA",           # fit every model on the first
     "columns": ["mode", "runs"],                  # the table's columns
     "models": [{"name": "mode 0", "file": "structures/a.mae",
                 "trajectory": "run.dcd",          # optional
                 "group": "modes", "shown": true, "ligand": "resname LIG",
                 "carbon": "yellow", "row": {"mode": 0, "runs": 12},
                 "reps": [{"sel": "all", "style": "sticks", "color": "element"}]},
                {"name": "pocket 1", "file": "sites.pqr", "spheres": true,
                 "residue": 1, "radius": 0.5, "color": "red", "label": "1"}]}

Models load when first shown, so a triage of a thousand runs opens at once.
The table lists every model; the page shows one model of a group at a time
when a row is clicked, and steps through them with the arrow keys.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .session import CG_IONS, CG_POLYMER, CG_SOLVENT, IONS, LIGAND, POCKET, POLAR, Session

#: what poses are fitted on: alpha carbons, or a coarse-grained protein's
#: backbone beads (Martini BB, SIRAH GC), as boonza modes fits its medoids
ALIGN = "(protein and name CA) or name BB GC"
#: ligand carbons of each mode in turn, as boonza modes' sessions colour them
MODE_COLOURS = ("yellow", "magenta", "green", "orange", "cyan", "salmon", "purple", "lime",
                "slate", "wheat", "pink", "teal")  # fmt: skip
#: the first ten pockets each a colour of their own, the rest gray: not red or
#: yellow (a cartoon's helices and strands), white (its coil) or pink (the selection)
POCKET_COLOURS = ("cyan", "green", "blue", "orange", "purple", "magenta", "lime", "teal",
                  "slate", "wheat")  # fmt: skip
#: boonza cavity's pharmacophore codes: donor sky blue, acceptor salmon, cation blue,
#: anion red, aromatic orange, hydrophobe green
PHARM_COLOURS = {"DON": "#87ceeb", "ACC": "#fa8072", "CAT": "#3f6fff", "ANI": "#ff3030",
                 "ARO": "#ffa500", "HYD": "#4caf50"}  # fmt: skip


#: a clone with fewer chain residues than this is drawn as its atoms, not a ribbon
MIN_RIBBON = 5
#: split refuses to make more models than this
SPLIT_MAX = 200
#: the colours of successive Binding Sites results (their spheres), so two are told apart
SITE_COLORS = ("orange", "cyan", "magenta", "yellow", "green")
#: where a series' logD and ionised form are worked out, physiological by default
PH = 7.4
#: the backbones a new peptide can be built in (boonza.build.CONFORMATIONS, less its aliases)
PEPTIDE_CONFORMATIONS = ("helix", "sheet", "extended", "polyproline")


@dataclass
class Model:
    """One entry of the viewer: loaded by ``load`` the first time it is needed."""

    name: str
    load: Callable[[], Session]
    group: str = ""
    shown: bool = True
    row: dict = field(default_factory=dict)
    label: str = ""  # drawn at the model's centre (pocket numbers)
    color: str = ""  # its protein's colour (cartoon and carbons): a name or #rrggbb
    swatch: str = ""  # its swatch in the list, when not its protein's colour (a site's points)
    # its own numbers for the view's corner, as Viewer.summary's, shown while it is current
    summary: list = field(default_factory=list)
    # tied to frame i of another model, by name: {"model": name, "i": i} (a site and the
    # MD frame it was found in); showing this one shows that one at that frame
    frame: dict | None = None
    # a design's receptor (a series member's): the model it is made against, by index
    receptor: int | None = None
    # a result of Binding Sites: what was found over another model's trajectory (the
    # report of Session.binding_sites, with "of": that model and "map": its density)
    sites: dict | None = None
    closed: bool = False
    _session: Session | None = None

    def info(self) -> dict:
        out = {"name": self.name, "group": self.group, "shown": self.shown,
               "row": self.row, "label": self.label}  # fmt: skip
        if self.color:
            out["color"] = self.color
        if self.swatch:
            out["swatch"] = self.swatch
        if self.summary:
            out["summary"] = self.summary
        if self.sites:
            out["sites"] = self.sites
        if self.frame:
            out["frame"] = self.frame
        if self.receptor is not None:
            out["receptor"] = self.receptor
        return out


#: the membranes Build | Membrane Builder makes, and the force fields it makes them in
MEMBRANE_SHAPES = ("bilayer", "trilayer", "vesicle", "tube")
MEMBRANE_MODELS = {"martini3": 3, "martini3.lipidome": 3, "martini2": 2}


def _membrane_model(model: str) -> int:
    if model == "aa":
        raise ValueError("an all-atom membrane is not built yet: build it in Martini 3, which "
                         "is what it will be equilibrated in and mapped back from")  # fmt: skip
    if model not in MEMBRANE_MODELS:
        raise ValueError(f"a membrane is built in one of {', '.join(MEMBRANE_MODELS)}, "
                         f"not {model!r}")  # fmt: skip
    return MEMBRANE_MODELS[model]


def _membrane_lipids(model: str) -> list[str]:
    """The lipid files boonza carries for a builder's model."""
    from .. import martini as mt

    _membrane_model(model)
    return mt.lipid_files(model)


class Viewer:
    """The models a page shows; ``align`` fits each onto the first as it loads."""

    def __init__(self, models: list[Model], title: str = "", columns=(), align: str | None = None):
        self.models = list(models)  # none: an empty view, to build or open into
        self.title = title
        self.columns = list(columns)
        self.align = align
        self.page = None  # a saved session's page state, handed to the page as it opens
        self.maps: list = []  # density maps (maps.Map), drawn over the models
        # a few numbers about the whole view, drawn in its top-right corner:
        # [{"label": ..., "value": ..., "title": what it is}]
        self.summary: list[dict] = []
        self._lock = threading.RLock()
        self._properties: dict[int, tuple] = {}  # series_properties, by member
        # what a ligand gets where the force fields have no template (Minimize,
        # Dynamics, Binding Energy, a torsion profile): set_ligandff
        self.ligandff, self.charge_model = "gaff-2.11", "auto"

    def set_ligandff(self, ligandff: str, charge_model: str = "auto") -> None:
        """The force field of every model's ligands from here on: GAFF2 or an OpenFF
        force field (boonza.viewer.edit.LIGAND_FORCE_FIELDS), and where an OpenFF
        ligand's charges come from (boonza.openff.CHARGE_MODELS).  A model that carries
        its own force field (a boonza md run) keeps it."""
        from .edit import check_ligandff

        ligandff, charge_model = str(ligandff), str(charge_model or "auto")
        if not ligandff.startswith("openff"):
            charge_model = "auto"  # GAFF2 has AM1-BCC alone
        check_ligandff(ligandff, charge_model)
        self.ligandff, self.charge_model = ligandff, charge_model

    def __len__(self) -> int:
        return len(self.models)

    def session(self, m: int) -> Session:
        if not 0 <= m < len(self.models):
            raise IndexError(f"model {m} of {len(self.models)}")
        model = self.models[m]
        with self._lock:
            if model._session is None:
                s = model.load()
                if self.align and m:
                    self._fit(s, self.session(0))
                if getattr(model, "upload", None) is not None:
                    s.path = model.upload  # where Save suggests: the folder it runs in
                model._session = s
            model._session.ligandff = self.ligandff
            model._session.charge_model = self.charge_model
            return model._session

    def _fit(self, s: Session, ref: Session) -> None:
        from ..align import superpose

        a, b = s.system.select(self.align).ids, ref.system.select(self.align).ids
        if len(a) < 3 or len(b) < 3:
            return
        # the same system pairs in order, another one by sequence
        onto = ref.system
        if ref.trajectory is not None:  # a trajectory is drawn as its frames, glued: onto the first
            onto = onto.clone()
            onto.positions = np.asarray(ref.frame(0)[0], float)
        superpose(s.system, onto, sel=self.align,
                  match="order" if len(a) == len(b) else "sequence")  # fmt: skip
        s.set_glue(s.whole, s.center, s.fit, s.glued)  # drop frames cached before the fit

    def fit_models(self, sel: str) -> None:
        """Superpose every model onto the first on ``sel`` (``boonza view --fit`` with
        several models): those open already now, the others as they load."""
        with self._lock:
            if len(self.models) < 2:
                return
            if len(self.session(0).system.select(sel).ids) < 3:
                raise ValueError(f"--fit: fewer than 3 atoms of {self.models[0].name} in {sel!r}")
            loaded = [m._session for m in self.models[1:] if m._session is not None]
            self.align = sel
            for s in loaded:
                self._fit(s, self.session(0))

    def listing(self) -> dict:
        from .edit import GROUPS, ligand_force_fields

        out = {"title": self.title, "columns": self.columns, "groups": GROUPS,
               "ligandffs": ligand_force_fields(),
               "models": [{**m.info(), "closed": m.closed} for m in self.models],
               "maps": [m.info() for m in self.maps]}  # fmt: skip
        if self.page is not None:
            out["page"] = self.page
        if self.summary:
            out["summary"] = self.summary
        return out

    def save_session(self, path, page: dict) -> str:
        """The whole session in one file (a zip): every open model as it is now (DMS,
        edits included; a trajectory by its path), every open density map (its grid,
        so the session does not depend on the file it came from), and the page's state
        (``page``: what each atom shows, colours, selection, meters, the camera, each
        map's level and look)."""
        import io
        import tempfile
        import zipfile

        from ..io import save

        path = Path(path).expanduser()
        if path.suffix != ".bview":
            path = path.with_suffix(".bview")
        entries = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            for k, m in enumerate(self.models):
                if m.closed:
                    continue
                s = self.session(k)
                f = Path(tmp) / f"model{k}.dms"
                save(s.system, f)
                z.write(f, f"models/model{k}.dms")
                traj = s.trajectory
                entries.append({
                    "index": k, "name": m.name, "group": m.group, "shown": m.shown, "row": m.row,
                    "receptor": self.receptor(k),
                    "label": m.label, "file": f"models/model{k}.dms", "title": s.title,
                    "trajectory": str(Path(traj.path).resolve()) if traj is not None else None,
                    "atoms": s.ids.tolist() if s.ids is not None else None,
                    "ligand": s.ligand, "carbon": s.carbon, "reps": s.reps, "cg": s.cg,
                    "radii": s.radii.tolist() if s.radii is not None else None,
                    "glue": {"whole": s.whole, "center": s.center, "fit": s.fit},
                })  # fmt: skip
            kept = []
            for k, m in enumerate(self.maps):
                if m.closed:
                    continue
                grid = io.BytesIO()
                np.save(grid, np.asarray(m.values, np.float32))
                z.writestr(f"maps/map{k}.npy", grid.getvalue())
                kept.append({"index": k, "name": m.name, "file": f"maps/map{k}.npy",
                             "path": m.path, "origin": m.origin.tolist(),
                             "delta": m.delta.tolist(), "unit": m.unit})  # fmt: skip
            z.writestr("session.json", json.dumps({
                "format": "boonza view session", "version": 1, "title": self.title,
                "columns": self.columns, "models": entries, "maps": kept,
                "page": page}))  # fmt: skip
        return str(path)

    def open(self, path) -> list[int]:
        """Add the models of a file or folder (as from_paths reads it); their indices.
        A PDB ID that is not a file here is fetched (:meth:`fetch`)."""
        path = Path(path).expanduser()
        if not path.exists() and is_pdb_id(str(path)):
            return self.fetch(str(path))
        if not path.exists():
            raise FileNotFoundError(path)
        around = None
        if path.suffix.lower() == ".mtz" and any(not m.closed for m in self.models):
            from .maps import extent  # its maps cover the first model open

            first = next(k for k, m in enumerate(self.models) if not m.closed)
            around = extent(self.session(first).system.positions)
        opened = from_paths([path], around=around)
        new = opened.models
        if opened.page is not None:  # a session: its page state, by the new indices
            self.page = {**opened.page, "offset": len(self.models),
                         "mapOffset": len(self.maps)}  # fmt: skip
        self.maps += opened.maps  # a map is drawn over the models: it adds none
        start = len(self.models)
        self.models += new
        for m in new:  # receptors by index in what was opened: now after what is here
            if m.receptor is not None:
                m.receptor += start
        taken = {m.group for m in self.models[:start]}
        renamed: dict[str, str] = {}
        for m in new:
            if self.title and m.group == "":
                m.group = "files"
            if m.group.startswith("series") and (m.group in taken or m.group in renamed):
                if m.group not in renamed:  # a series of that name is open: the next one
                    k = next(k for k in range(1, len(self.models) + 2)
                             if f"series {k}" not in taken | set(renamed.values()))  # fmt: skip
                    renamed[m.group] = f"series {k}"
                m.group = renamed[m.group]
        return list(range(start, start + len(new)))

    def fetch(self, code: str, folder=None) -> list[int]:
        """Download a PDB entry (mmCIF, from RCSB) into ``folder`` (default the one
        boonza view was started in) and open it."""
        return self.open(fetch_pdb(code, folder))

    def build(self, smiles: str, centre=(0.0, 0.0, 0.0), name: str = "") -> list[int]:
        """A new model of one molecule from SMILES (3D, hydrogens added), centred at
        ``centre``: what the builder starts from when no model can take it."""
        from ..system import System
        from .edit import add_molecule

        s = System()
        add_molecule(s, smiles, np.asarray(centre, float))
        k = sum(1 for m in self.models if m.group == "built") + 1
        name = name or f"molecule {k}"
        # every atom, hydrogens too: they are where the builder grows the molecule
        reps = [{"sel": "all", "style": "ballstick", "color": "element"}]
        session = Session(s, title=name, reps=reps)
        self.models.append(Model(name, lambda: session, group="built", _session=session))
        return [len(self.models) - 1]

    def build_peptide(self, sequence: str, conformation: str = "helix",
                      centre=(0.0, 0.0, 0.0)) -> list[int]:  # fmt: skip
        """A new model of a peptide from its one-letter ``sequence``, centred at
        ``centre``: what the Protein Builder starts from, since Mutate, Extend and Caps
        all need a residue to work on.  ``conformation`` is one of
        :data:`boonza.build.CONFORMATIONS`.  It is protonated as a structure read from
        a file would be (charged termini, Lys, Arg, Asp and Glu charged), so the force
        field's templates match it as it stands."""
        from ..build import CONFORMATIONS, peptide
        from .edit import ONE_LETTER, protonate

        seq = "".join(str(sequence).split()).upper()
        if not seq:
            raise ValueError("give a sequence in one-letter codes, e.g. ACDEFK")
        bad = sorted(set(seq) - set(ONE_LETTER.values()))
        if bad:
            raise ValueError(f"not one of the twenty amino acids: {' '.join(bad)} "
                             "(one-letter codes, e.g. ACDEFK)")  # fmt: skip
        if conformation not in CONFORMATIONS:
            raise ValueError(f"conformation must be one of {', '.join(PEPTIDE_CONFORMATIONS)}")
        s = peptide(seq, conformation=conformation)
        s = s.clone(np.flatnonzero(np.asarray(s.atoms["anum"]) > 1))
        protonate(s)
        s.positions = np.asarray(s.positions, float) - np.asarray(s.positions, float).mean(0) \
            + np.asarray(centre, float)  # fmt: skip
        name = f"peptide {seq}" if len(seq) <= 12 else f"peptide {seq[:10]}... ({len(seq)})"
        # every atom, hydrogens too, as a built molecule is drawn
        reps = [{"sel": "all", "style": "ballstick", "color": "element"}]
        session = Session(s, title=name, reps=reps)
        self.models.append(Model(name, lambda: session, group="built", _session=session))
        return [len(self.models) - 1]

    def lipids(self, model: str = "martini3") -> list[dict]:
        """The lipids a membrane of ``model`` can be made of: every molecule of the lipid
        topologies boonza carries for that force field, read from the files themselves,
        each with the beads it has there (names, types, a straight layout and the bonds),
        so the page can list them and draw the one being considered.  POPC is not the
        same molecule in Martini 2, in Martini 3 and in atoms, which is why the list is
        the force field's own and is read again for each."""
        from .. import martini as mt

        itps = _membrane_lipids(model)
        cache = self.__dict__.setdefault("_lipids", {})
        if model not in cache:
            cache[model] = [
                {"name": t.name, "charge": round(t.charge, 3), "beads": t.names,
                 "types": t.types, "xyz": np.round(t.xyz, 2).ravel().tolist(),
                 "bonds": [list(b) for b in t.bonds]}
                for t in mt.lipid_templates(itps).values()]  # fmt: skip
        return cache[model]

    def build_membrane(self, shape: str = "bilayer", model: str = "martini3",
                       upper: dict | None = None, lower: dict | None = None,
                       protein: int | None = None, frame: int = 0, copies: int = 1,
                       distance: float = 3.0, size=None, radius: float = 8.0,
                       length: float = 10.0, area_per_lipid: float = 60.0,
                       water: float = 2.5, salt: float = 0.15, elastic: bool = True,
                       folder: str = "", seed: int = 0, between: dict | None = None,
                       separation: float = 6.0, numbers: bool = False,
                       elastic_kJ: float = 700.0, elastic_nm: float = 0.9,
                       elastic_lower_nm: float = 0.0) -> tuple[list[int], dict]:  # fmt: skip
        """A new model of a coarse-grained membrane in water: a flat bilayer, a vesicle
        or a tube (:data:`MEMBRANE_SHAPES`) of ``upper``/``lower`` (lipid -> share; the
        outer and inner leaflets of a curved one), as :func:`boonza.martini.bilayer`,
        ``vesicle`` and ``tube`` build them.  Lengths are in nm.

        ``protein`` is the model to put in it: an all-atom structure, coarse-grained
        here (with an elastic network unless ``elastic`` is off) where it is in
        ``frame``, taken to be oriented as the membrane guides show -- its z the
        membrane normal, its z = 0 the midplane, +z the outside of a curved membrane.
        ``copies`` of it are ``distance`` nm apart at least.

        With ``folder`` the system is also written there as boonza md runs it
        (``cg.dms``, the topology and ``view.dms``).  Returns the new model and what
        was built: each leaflet's lipids and the area the protein covers in it."""
        from .. import martini as mt
        from ..io import save

        version = _membrane_model(model)
        if shape not in MEMBRANE_SHAPES:
            raise ValueError(f"a membrane is one of {', '.join(MEMBRANE_SHAPES)}, not {shape!r}")
        if not upper:
            raise ValueError("give the lipids of the membrane, e.g. POPC")
        itps = _membrane_lipids(model)
        cg = None
        if protein is not None:
            a = self.session(int(protein))
            if a.cg:
                raise ValueError(f"{self.models[int(protein)].name} is coarse-grained already: "
                                 "a membrane is built around the all-atom structure, which is "
                                 "coarse-grained for it")  # fmt: skip
            # the network's strength and reach are boonza md's --elastic-kJ and -nm
            cg = mt.martinize(self._piece(int(protein), None, frame), elastic=bool(elastic),
                              elastic_fc=float(elastic_kJ), elastic_upper=10 * float(elastic_nm),
                              elastic_lower=10 * float(elastic_lower_nm),
                              forcefield=mt.FORCEFIELD_FOR[version])  # fmt: skip
        apart = cg is not None and int(copies) > 1 and distance is not None
        common = {
            "area_per_lipid": float(area_per_lipid),
            "water": 10 * float(water),
            "salt": float(salt),
            "protein": cg,
            "protein_origin": True,
            "martini": version,
            "seed": int(seed),
            "copies": int(copies),
            # between copies: one protein keeps no distance from its own images
            "protein_distance": 10 * float(distance) if apart else None,
        }
        xy = [10 * float(v) for v in (size or [])]
        built = mt.membrane(itps, shape, upper, lower or None,
                            size=None if not xy else xy[0] if len(xy) == 1 else tuple(xy[:2]),
                            numbers=bool(numbers), between=between if shape == "trilayer" else None,
                            separation=10 * float(separation), radius=10 * float(radius),
                            length=10 * float(length), **common)  # fmt: skip
        system = built.system()
        viewing = built.for_viewing(system)
        if protein is not None:
            built.membrane["left_out"] = self._left_out(int(protein))
        report = {**built.membrane, "model": f"Martini {version}", "beads": int(built.nbeads),
                  "box": [round(float(v) / 10, 2) for v in np.diag(built.cell)],
                  "solvent": dict(built.solvent)}  # fmt: skip
        if folder:
            d = Path(folder).expanduser()
            built.save(d, system=system)
            save(viewing, d / "view.dms")
            report["folder"] = str(d)
        # the files are in the box, as boonza md runs them; the model is where the
        # guides were, so a protein placed against them is still where it was put
        turn, shift = _membrane_frame(shape, built, cg if int(copies) == 1 else None)
        for s in (system, viewing):
            s.positions = np.asarray(s.positions, float) @ turn.T + shift
            s.cell = np.diag(np.abs(turn) @ np.diag(np.asarray(built.cell, float)))
        corners = np.array(list(np.ndindex(2, 2, 2)), float) * np.diag(built.cell)
        origin = (corners @ turn.T + shift).min(0)
        base = shape if protein is None else f"{self.models[int(protein)].name} in a {shape}"
        # the lipids are the membrane, not ligands of the protein: drawn by kind, with
        # no binding site picked out around each of them
        reps = [(CG_POLYMER, "cartoon", "chain", "protein"),
                (f"not {CG_POLYMER} and not resname {CG_SOLVENT}", "sticks", "resname", "lipids"),
                (f"resname {CG_IONS}", "spheres", "resname", "ions")]  # fmt: skip
        reps = [{"sel": sel, "style": style, "color": color, "label": label}
                for sel, style, color, label in reps if len(viewing.select(sel))]  # fmt: skip
        names = " ".join(dict.fromkeys(name for name, _, _ in built.lipids))
        ligand = f"not {CG_POLYMER} and not resname {CG_SOLVENT} {names}"
        k = self._add_piece(viewing, base, "built", True, reps, ligand)
        # what Membrane Builder's Run needs: the same beads with their force field
        self.models[k].membrane = {
            "system": system,
            "shape": shape,
            "built": built,
            "viewing": viewing,
            "turn": turn,
            "folder": Path(folder).expanduser() if folder else None,
        }
        self.session(k).box_origin = [round(float(v), 3) for v in origin]
        return [k], report

    def plan_membrane(self, shape: str = "bilayer", model: str = "martini3",
                      upper: dict | None = None, lower: dict | None = None,
                      protein: int | None = None, frame: int = 0, copies: int = 1,
                      distance: float | None = None, size=None, radius: float = 8.0,
                      length: float = 10.0, area_per_lipid: float = 60.0, between=None,
                      separation: float = 6.0, numbers: bool = False) -> dict:  # fmt: skip
        """What :meth:`build_membrane` would build of the same arguments, without
        building it: the size, and each leaflet's protein area, lipid area and lipids
        (boonza.martini.plan, the builder's own arithmetic), with the protein where it
        is now.  Quick enough to ask at every change: the protein is coarse-grained
        once, and its beads are moved with it for as long as it only moves or turns."""
        from .. import martini as mt

        version = _membrane_model(model)
        if not upper:
            raise ValueError("give the lipids of the membrane, e.g. POPC")
        points = None
        if protein is not None:
            a = self.session(int(protein))
            if a.cg:
                raise ValueError(f"{self.models[int(protein)].name} is coarse-grained already")
            points = self._beads(int(protein), int(frame), version)
        apart = points is not None and int(copies) > 1 and distance is not None
        xy = [10 * float(v) for v in (size or [])]
        out = mt.plan(_membrane_lipids(model), shape, upper, lower or None,
                      size=None if not xy else xy[0] if len(xy) == 1 else tuple(xy[:2]),
                      numbers=bool(numbers), between=between if shape == "trilayer" else None,
                      separation=10 * float(separation), radius=10 * float(radius),
                      length=10 * float(length), area_per_lipid=float(area_per_lipid),
                      points=points, copies=int(copies),
                      protein_distance=10 * float(distance) if apart else None)  # fmt: skip
        if "size" in out:
            out["size"] = [round(float(v) / 10, 2) for v in out["size"]]  # nm, as it was asked
        if protein is not None:
            out["left_out"] = self._left_out(int(protein))
        return out

    def _left_out(self, m: int) -> list[dict]:
        """What of model ``m`` a membrane is built without: the residues that are not
        protein, which coarse-graining the protein leaves behind -- a bound lipid, a
        ligand, an ion, the waters.  [{"name", "residues", "atoms"}], the largest first;
        nothing says so otherwise, and a holo structure is then run as an apo one."""
        s = self.session(m).system
        kept = np.zeros(s.natoms, bool)
        kept[s.select("protein").ids] = True
        of = np.asarray(s.atoms["residue"])
        names = np.asarray(s.residues["name"])
        gone: dict[str, list] = {}
        for r in np.unique(of[~kept]).tolist():
            entry = gone.setdefault(str(names[r]), [0, 0])
            entry[0] += 1
            entry[1] += int(((of == r) & ~kept).sum())
        largest = sorted(gone.items(), key=lambda kv: -kv[1][1] / kv[1][0])
        return [{"name": k, "residues": n, "atoms": a} for k, (n, a) in largest]

    def _beads(self, m: int, frame: int, version: int) -> np.ndarray:
        """Where model ``m``'s beads would be, coarse-grained as it stands in ``frame``.
        Mapping it takes seconds and moving it against the guides changes nothing of
        the mapping, so the beads are kept with the atoms they were made from and
        carried by the turn and shift that take those atoms to where they are now;
        anything else (an edit, another conformation) maps it again."""
        from .. import martini as mt

        piece = self._piece(m, None, frame)
        now = np.asarray(piece.positions, float)
        cache = self.__dict__.setdefault("_bead_cache", {})
        kept = cache.get((m, version))
        if kept is not None and kept[0].shape == now.shape:
            then, beads = kept
            p, q = then - then.mean(0), now - now.mean(0)
            u, _, vt = np.linalg.svd(p.T @ q)
            d = np.sign(np.linalg.det(u @ vt))
            turn = (u * [1.0, 1.0, d]) @ vt  # then @ turn is now, as near as a turn gets
            if np.abs(p @ turn - q).max() < 0.01:
                return (beads - then.mean(0)) @ turn + now.mean(0)
        cg = mt.martinize(piece, elastic=False, forcefield=mt.FORCEFIELD_FOR[version])
        beads = np.asarray(cg.positions, float)
        cache[(m, version)] = (now, beads)
        return beads

    #: the most numbers a run sends the page to play back (beads x 3 x frames)
    MEMBRANE_PLAYBACK = 1_500_000

    @staticmethod
    def _write_membrane(kept: dict, xyz, cell, session) -> str | None:
        """The folder a membrane was written to when it was built, written again as a
        run left it: ``boonza md FOLDER/topol.top`` then goes on from there, not from
        the lattice.  The model is where the guides were; the files are in the box."""
        from ..io import save

        folder, built = kept.get("folder"), kept.get("built")
        if folder is None or built is None:
            return None
        turn = np.asarray(kept["turn"], float)
        lengths = np.diag(np.asarray(cell, float))
        corner = np.asarray(getattr(session, "box_origin", None) or [0.0, 0.0, 0.0], float)
        corners = (corner + np.array(list(np.ndindex(2, 2, 2)), float) * lengths) @ turn
        box = np.diag(np.abs(turn).T @ lengths)
        inside = np.asarray(xyz, float) @ turn - corners.min(0)
        system, viewing = kept["system"].clone(), kept["viewing"].clone()
        for s in (system, viewing):
            s.positions, s.cell = inside, box
        built.positions, built.cell = inside.copy(), box
        built.save(folder, system=system)
        save(viewing, folder / "view.dms")
        return str(folder)

    def run_membrane(self, m: int, nanoseconds: float = 1.0, temperature: float = 310.0,
                     pressure: bool = True, path: bool = True, seed: int = 0,
                     progress=None) -> dict:  # fmt: skip
        """Coarse-grained dynamics of a membrane :meth:`build_membrane` built, from
        where its beads are now: minimized, stepped up to 20 fs and run
        ``nanoseconds`` at ``temperature`` K.  ``pressure``: 1 bar, a bilayer's x and
        y together and its z free, a vesicle's or a tube's box as one; without it the
        box stays as built.  The model is left at the last frame, its box with it, and
        with ``path`` the run comes back to play: every bead but the water, which is
        not drawn.  ``progress`` is called with the fraction of the run done."""
        from .. import martini as mt

        if not 0 <= m < len(self.models):
            raise IndexError(f"model {m} of {len(self.models)}")
        kept = getattr(self.models[m], "membrane", None)
        if kept is None:
            raise ValueError("not a membrane built here: Build | Membrane Builder builds one")
        session = self.session(m)
        session._editable()
        system = kept["system"]
        if session.system.natoms != system.natoms:
            raise ValueError("this membrane's beads were edited since it was built, so its "
                             "force field no longer describes it: build it again")  # fmt: skip
        system.positions = np.array(session.system.positions, float)
        flat = kept["shape"] in ("bilayer", "trilayer")
        drawn = np.setdiff1d(np.arange(system.natoms), system.select("resname W PW WF").ids)
        shown = int(np.clip(self.MEMBRANE_PLAYBACK // max(1, 3 * len(drawn)), 5, 60))
        # the engine is the library's (boonza.martini.settle): this is what is asked of
        # it, and what the page is given back
        ran = mt.settle(system, nanoseconds, temperature,
                        coupling=None if not pressure else "membrane" if flat else "isotropic",
                        corner=getattr(session, "box_origin", None), keep=drawn,
                        frames=shown,
                        seed=seed, progress=progress,
                        stage=getattr(progress, "stage", None))  # fmt: skip
        xyz, cell, steps = ran["positions"], ran["cell"], ran["steps"]
        before, energies, shots = ran["energy_before"], ran["energies"], ran["shots"]
        with session._lock:
            session._remember()
            session.system.positions = xyz
            if getattr(session, "box_origin", None) is not None:
                session.box_origin = [round(float(v), 3) for v in ran["corner"]]
            session.system.cell = cell
            system.cell = cell
            out = session._changed(topology=False)
        written = self._write_membrane(kept, xyz, cell, session)
        report = {"nanoseconds": nanoseconds, "steps": steps, "temperature": temperature,
                  "pressure": bool(pressure), "energy_before": round(before, 1),
                  "energy_after": round(energies[-1][1], 1),
                  "box": [round(float(v) / 10, 2) for v in np.diag(cell)]}  # fmt: skip
        if written:
            report["folder"] = written
        if path:
            whole = {"atoms": drawn.tolist(), "iterations": [k for k, _ in shots],
                     "frames": [np.round(x, 2).ravel().tolist() for _, x in shots],
                     "energy": [[k, round(e, 1)] for k, e in energies],
                     "stages": [["dynamics", 0]]}  # fmt: skip
            report["path"] = _split_path(whole, [(m, None)])
        return {**out, **report}

    def upload(self, name: str, data: bytes) -> list[int]:
        """A file the page sent (dropped or picked in the browser): written to a folder
        of its own, opened, and saved by default where boonza view was started."""
        import atexit
        import shutil
        import tempfile

        name = Path(name).name
        if not name or name.startswith("."):
            raise ValueError("a file needs a name")
        if getattr(self, "_uploads", None) is None:
            self._uploads = Path(tempfile.mkdtemp(prefix="boonza-view-"))
            atexit.register(shutil.rmtree, self._uploads, True)
        path = self._uploads / name
        path.write_bytes(data)
        added = self.open(path)
        for k in added:
            self.models[k].upload = Path.cwd() / name
        return added

    def copy_into(self, src: int, dst: int, atoms=None, frame: int = 0) -> dict:
        """Copy model ``src``'s ``atoms`` (default all) into model ``dst`` where they
        are (a built ligand into its protein); undone as an edit of ``dst``."""
        if src == dst:
            raise ValueError("copy into another model")
        a, b = self.session(src), self.session(dst)
        b._editable()
        piece = a.system.clone(atoms if atoms else None)
        pos = np.asarray(a.frame(frame)[0], float)
        piece.positions = pos[np.asarray(atoms, np.int64)] if atoms else pos
        with b._lock:
            b._remember()
            new = b.system.append(piece)
            return {**b._changed(topology=True), "added": len(new)}

    # --- clones and splits: new models of a model's atoms --------------------------------

    def _piece(self, src: int, atoms, frame: int):
        """Model ``src``'s ``atoms`` (default all) as a system of their own, where they
        are in ``frame``."""
        a = self.session(src)
        if a.radii is not None:
            raise ValueError(
                "a model of points is not copied: its atoms are spheres, not molecules"
            )
        ids = None if atoms is None else np.asarray(atoms, np.int64)
        if ids is not None and (len(ids) == 0 or ids.min() < 0 or ids.max() >= a.system.natoms):
            raise ValueError("select the atoms first")
        piece = a.system.clone(None if ids is None else ids.tolist())
        pos = np.asarray(a.frame(frame)[0], float)
        piece.positions = pos if ids is None else pos[ids]
        return piece

    def _add_piece(self, piece, name: str, group: str, cg: bool, reps=None,
                   ligand: str | None = None) -> int:  # fmt: skip
        """A new model of ``piece``.  A stretch of chain gets the cartoon and all that goes
        with it; a few residues have too little to draw a ribbon of, and would come up
        empty, so they are drawn as their atoms."""
        from ..analyze import chain_residues

        if reps is None and not cg and len(chain_residues(piece)) < MIN_RIBBON:
            reps = [{"sel": "all", "style": "sticks", "color": "element"}]
        names = {m.name for m in self.models if not m.closed}
        tries = itertools.chain([name], (f"{name} {k}" for k in itertools.count(2)))
        unique = next(x for x in tries if x not in names)
        session = Session(piece, title=unique, reps=reps, cg=cg, ligand=ligand)
        self.models.append(Model(unique, lambda: session, group=group, _session=session))
        return len(self.models) - 1

    def clone(self, src: int, atoms=None, frame: int = 0) -> list[int]:
        """A new model of model ``src``'s ``atoms`` (default all) where they are.  Named
        for what it holds when that is one residue or one chain."""
        piece = self._piece(src, atoms, frame)
        base = self.models[src].name
        if atoms is None:
            what = "copy"
        elif piece.nresidues == 1:
            what = f"{str(piece.residues['name'][0]).strip()}{int(piece.residues['resid'][0])}"
        else:
            chains = {str(x).strip() for x in np.asarray(piece.chains["name"])}
            what = f"chain {chains.pop()}" if len(chains) == 1 and "" not in chains else "copy"
        return [self._add_piece(piece, f"{base} {what}", "copies", self.session(src).cg)]

    def split(self, src: int, by: str = "chain", frame: int = 0) -> list[int]:
        """Model ``src`` as a new model per chain (by name: a file can give a protein and
        the ligand on it one chain, under one name) or per molecule (bonded atoms).  Water
        and ions are one more model together, wherever they are filed, or a solvated run
        would be a hundred thousand models and a dimer's chains would carry their waters.
        The original is left as it is."""
        if by not in ("chain", "molecule"):
            raise ValueError("split by chain or molecule")
        a = self.session(src)
        s = a.system
        base = self.models[src].name
        solvent = np.zeros(s.natoms, bool)
        solvent[s.select(f"resname {CG_SOLVENT}" if a.cg else f"water or {IONS}").ids] = True
        if by == "chain":
            res_chain = np.asarray(s.residues["chain"])[np.asarray(s.atoms["residue"])]
            names = np.array([str(x).strip() for x in np.asarray(s.chains["name"])], dtype=object)
            # chains without a name are told apart by their place
            labels = np.array([n or f"{k + 1}" for k, n in enumerate(names)], dtype=object)
            keys = labels[res_chain]
        else:
            keys = np.asarray(s.fragids)
        pieces = {}
        for key in dict.fromkeys(keys[~solvent].tolist()):
            pieces[key] = np.flatnonzero((keys == key) & ~solvent)
        if len(pieces) + bool(solvent.any()) < 2:
            raise ValueError(f"{base} has only one {by}: nothing to split")
        if len(pieces) > SPLIT_MAX:
            raise ValueError(f"{base} has {len(pieces)} {by}s, more than {SPLIT_MAX} models: "
                             "select what you want and clone it instead")  # fmt: skip
        group = f"{base} by {by}"
        added = []
        for key, ids in pieces.items():
            piece = self._piece(src, ids, frame)
            if by == "chain":
                name = f"{base} chain {key}"
            else:
                res = str(piece.residues["name"][0]).strip()
                name = (
                    f"{base} {res}{int(piece.residues['resid'][0])}"
                    if piece.nresidues == 1
                    else f"{base} molecule {key + 1}"
                )
            added.append(self._add_piece(piece, name, group, a.cg))
        if solvent.any():
            ids = np.flatnonzero(solvent)
            added.append(
                self._add_piece(self._piece(src, ids, frame), f"{base} solvent", group, a.cg)
            )
        return added

    # --- series: ligand designs, a model each, saved together as one SDF ---------------

    def series(self, group: str) -> list[int]:
        """The open members of series ``group``, in order."""
        out = [k for k, m in enumerate(self.models) if m.group == group and not m.closed]
        if not group.startswith("series") or not out:
            raise ValueError(f"no series {group!r}")
        return out

    def _member(self, s, group: str, name: str, receptor: int | None = None) -> int:
        reps = [{"sel": "all", "style": "ballstick", "color": "element"}]
        session = Session(s, title=name, reps=reps)
        self.models.append(Model(name, lambda: session, group=group, receptor=receptor,
                                 _session=session))  # fmt: skip
        return len(self.models) - 1

    def create_series(self, src: int, atoms, frame: int = 0) -> list[int]:
        """A series of designs from model ``src``'s ``atoms`` (a ligand, where it sits):
        a group of its own whose first member is a copy of them, with hydrogens when it
        had none, and ``src`` its receptor.  Members are edited on their own;
        :meth:`save_series` writes them."""
        from .edit import adjust_hydrogens

        a = self.session(src)
        atoms = [int(x) for x in atoms]
        if not atoms:
            raise ValueError("select the ligand first (double-click it)")
        if a.cg or a.radii is not None:
            raise ValueError("a series is of molecules with atoms, not beads or points")
        piece = a.system.clone(atoms)
        piece.positions = np.asarray(a.frame(frame)[0], float)[atoms]
        anum = np.asarray(piece.atoms["anum"])
        if not (anum == 1).any():  # a PDB entry's ligand: designs need its hydrogens
            adjust_hydrogens(piece, np.flatnonzero(anum > 1).tolist())
        taken = {m.group for m in self.models}
        k = next(k for k in range(1, len(self.models) + 2) if f"series {k}" not in taken)
        base = str(piece.residues["name"][0]).strip() or "design"
        # a design's copy starts a series against what the design was made against
        receptor = self.receptor(src) if self.models[src].group.startswith("series") else src
        return [self._member(piece, f"series {k}", f"{base}1", receptor=receptor)]

    def _base(self, m: int) -> str:
        """What a member's name numbers: its residue name (LIG of LIG3), else the name
        without its last digits."""
        name = self.models[m].name
        s = self.session(m).system
        res = str(s.residues["name"][0]).strip() if s.nresidues else ""
        if res and re.fullmatch(rf"{re.escape(res)}\d+", name):
            return res
        return re.sub(r"\d+$", "", name).strip() or "design"

    def _next_name(self, members: list[int]) -> str:
        """What a series' next design is called: its base, numbered past every member."""
        base = self._base(members[0])
        numbered = re.compile(rf"{re.escape(base)}(\d+)")
        used = [int(x.group(1)) for k in members if (x := numbered.fullmatch(self.models[k].name))]
        return f"{base}{max(used, default=0) + 1}"

    def add_to_series(self, m: int) -> list[int]:
        """A new member of model ``m``'s series: a copy of ``m``, to change into the next
        design, against the same receptor."""
        group = self.models[m].group
        members = self.series(group)
        name = self._next_name(members)
        return [self._member(self.session(m).system.clone(), group, name, self.receptor(m))]

    def join_series(self, src: int, group: str, atoms=None, frame: int = 0,
                    move: bool = False) -> list[int]:  # fmt: skip
        """Model ``src`` as the next design of open series ``group``, named as its next
        member and against its receptor.  ``atoms`` (a ligand picked out of a complex)
        join as a copy, as does a model of several frames or of another series; a whole,
        free, single-structure model is moved into the series as it is.  Either way the
        design gets hydrogens when it had none.  ``move``: a design of another series
        leaves it for this one instead of being copied (:meth:`_move`)."""
        from .edit import adjust_hydrogens

        members = self.series(group)
        model = self.models[src]
        if move and not atoms and model.group.startswith("series") and not model.closed:
            if model.group == group:
                raise ValueError(f"{model.name} is already in {group}")
            self._move(src, group)
            return [src]
        a = self.session(src)
        if a.cg or a.radii is not None:
            raise ValueError("a series is of molecules with atoms, not beads or points")
        atoms = [int(x) for x in atoms] if atoms else None
        name = self._next_name(members)
        receptor = self.receptor(members[0])
        if atoms is None and a.nframes == 1 and not model.group.startswith("series"):
            if any(not m.closed and m.receptor == src for m in self.models):
                raise ValueError(f"{model.name} is a receptor: designs are made against it")
            anum = np.asarray(a.system.atoms["anum"])
            if not (anum == 1).any():
                adjust_hydrogens(a.system, np.flatnonzero(anum > 1).tolist())
            model.name, model.group, model.receptor = name, group, receptor
            a.title = name
            return [src]
        ids = atoms if atoms is not None else list(range(a.system.natoms))
        piece = a.system.clone(ids)
        piece.positions = np.asarray(a.frame(min(frame, a.nframes - 1))[0], float)[ids]
        anum = np.asarray(piece.atoms["anum"])
        if not (anum == 1).any():
            adjust_hydrogens(piece, np.flatnonzero(anum > 1).tolist())
        return [self._member(piece, group, name, receptor)]

    def _move(self, m: int, group: str) -> None:
        """Design ``m`` into series ``group`` (open, or about to be: a split's), against
        its receptor.  It keeps its name -- a design is known by it -- unless a member
        there has it already, and then it is named as the series' next."""
        there = [
            k for k, x in enumerate(self.models) if x.group == group and not x.closed and k != m
        ]
        model = self.models[m]
        if there:
            if model.name in {self.models[k].name for k in there}:
                model.name = self._next_name(there)
                if model._session is not None:
                    model._session.title = model.name
            model.receptor = self.receptor(there[0])
        model.group = group

    def merge_series(self, group: str, into: str) -> list[int]:
        """Every design of series ``group`` moved into series ``into``, after its own
        (the model list keeps a series together), against ``into``'s receptor."""
        members = self.series(group)
        self.series(into)
        if group == into:
            raise ValueError(f"{group} cannot be merged into itself")
        for k in members:
            self._move(k, into)
        return members

    def split_series(self, members) -> list[int]:
        """``members`` of one series as a new series of their own, against the same
        receptor, with the names they have."""
        members = sorted({int(k) for k in members})
        if not members:
            raise ValueError("pick the designs to split off")
        if any(not 0 <= k < len(self.models) or self.models[k].closed for k in members):
            raise ValueError("a design to split off is not open")
        groups = {self.models[k].group for k in members}
        group = groups.pop()
        if groups or not group.startswith("series"):
            raise ValueError("the designs to split off are of one series")
        if len(members) == len(self.series(group)):
            raise ValueError(f"that is all of {group}: nothing to split it from")
        taken = {m.group for m in self.models}
        new = next(
            f"series {k}" for k in range(1, len(self.models) + 2) if f"series {k}" not in taken
        )
        for k in members:
            self._move(k, new)
        return members

    def series_properties(self, group: str) -> dict[int, dict]:
        """What RDKit computes from each member of series ``group``'s structure: MW,
        heavy atoms, cLogP (Crippen), TPSA, H-bond donors and acceptors (Lipinski) and
        rotatable bonds, by member.  A member RDKit cannot read has none.  Kept by each
        member's atoms, bonds and charges, so only an edited one is computed again.

        A member carrying a measured pKa (a ``pka_acid`` or ``pka_base`` field) has it
        used in place of the table, so that is part of the key too."""
        out = {}
        for k in self.series(group):
            s = self.session(k).system
            measured = measured_pka(self.models[k].row)
            key = (s.natoms, repr(sorted(measured.items())),
                   *(np.asarray(x).tobytes() for x in (
                       s.atoms["anum"], s.atoms["formal_charge"], s.bonds["i"], s.bonds["j"],
                       s.bonds["order"])))  # fmt: skip
            cached = self._properties.get(k)
            if cached is None or cached[0] != key:
                self._properties[k] = cached = (key, _properties(s, measured=measured))
            out[k] = cached[1]
        return out

    def set_note(self, m: int, note: str) -> None:
        """A design's note: shown in the model list, saved in the series' SDF."""
        note = " ".join(str(note).split())
        if note:
            self.models[m].row["note"] = note
        else:
            self.models[m].row.pop("note", None)

    def receptor(self, m: int) -> int | None:
        """The open model design ``m`` is made against, if any."""
        r = self.models[m].receptor
        if r is None or not 0 <= r < len(self.models) or self.models[r].closed:
            return None
        return r

    def set_receptor(self, group: str, r: int | None) -> None:
        """What every member of series ``group`` is made against (None: nothing)."""
        if r is not None:
            if not 0 <= r < len(self.models) or self.models[r].closed:
                raise ValueError(f"no model {r + 1}")
            if self.models[r].group.startswith("series"):
                raise ValueError("a receptor is a structure, not a design")
            s = self.session(r)
            if s.cg or s.radii is not None:
                raise ValueError("a receptor needs atoms, not beads or points")
        for k in self.series(group):
            self.models[k].receptor = r

    def _receptor_atoms(self, m: int, frame: int = 0):
        """Design ``m``'s receptor: its index, the atoms of it that count and their
        positions.  The molecules the design sits on are left out: the ligand it was
        made from, waters it displaces (any heavy atom within 1.5 A of one of its own)."""
        r = self.receptor(m)
        if r is None:
            raise ValueError("this design has no receptor: right-click it, Receptor")
        rec, design = self.session(r), self.session(m)
        pos = np.asarray(rec.frame(min(frame, rec.nframes - 1))[0], float)
        s = rec.system
        keep = np.ones(s.natoms, bool)
        small = s.select("not (protein or nucleic)").ids
        small = small[np.asarray(s.atoms["anum"])[small] > 1]
        mine = np.asarray(design.system.positions, float)
        mine = mine[np.asarray(design.system.atoms["anum"]) > 1]
        if len(small) and len(mine):
            from scipy.spatial import cKDTree

            near = small[[bool(x) for x in cKDTree(mine).query_ball_point(pos[small], 1.5)]]
            frag = np.asarray(s.fragids)
            keep[np.isin(frag, frag[near])] = False
        return r, np.flatnonzero(keep), pos

    def contacts(self, m: int, frame: int = 0) -> list:
        """Model ``m``'s polar contacts; a design's with its receptor, as
        ``[i, j, distance, receptor]`` (``j`` an atom of the receptor)."""
        from .session import POLAR_CONTACT

        if self.receptor(m) is None:
            return self.session(m).contacts(frame)
        design = self.session(m)
        r, keep, pos = self._receptor_atoms(m, frame)
        rec = self.session(r).system
        on = np.isin(np.asarray(design.system.atoms["anum"]), (7, 8))
        a = np.flatnonzero(on)
        polar = np.isin(np.asarray(rec.atoms["anum"]), (7, 8))
        polar[rec.select("water").ids] = False
        b = keep[polar[keep]]
        if not len(a) or not len(b):
            return []
        mine = np.asarray(design.system.positions, float)
        d = np.linalg.norm(mine[a][:, None] - pos[b][None], axis=2)
        i, j = np.nonzero(d <= POLAR_CONTACT)
        return [[int(a[x]), int(b[y]), round(float(d[x, y]), 2), r]
                for x, y in zip(i, j, strict=True)]  # fmt: skip

    def minimize(self, m: int, mode: str | None = None, path: bool = False, rem: bool = False,
                 **kw) -> dict:  # fmt: skip
        """Minimize model ``m`` (see :meth:`Session.minimize`); a design with a receptor
        in it (:meth:`minimize_design`) unless it is given its own restraints.  The
        path's atoms are split by the model they are in."""
        constrained = kw.get("fixed") is not None or kw.get("tethered") is not None
        if self.receptor(m) is not None and not constrained:
            return self.minimize_design(m, mode or "both", path=path,
                                        restraint=kw.get("restraint", 10.0), rem=rem,
                                        solvent=kw.get("solvent", "rf"),
                                        pocket=kw.get("pocket", POCKET),
                                        rest=kw.get("rest", "frozen"))  # fmt: skip
        protonated = _protonate_if_bare(self.session(m), m)
        out = _merge_prepared(self.session(m).minimize(mode=mode, path=path, rem=rem, **kw),
                              protonated, m)  # fmt: skip
        if "path" in out:
            out["path"] = _split_path(out["path"], [(m, None)])
        return out

    def dynamics(self, m: int, mode: str | None = None, path: bool = False, **kw) -> dict:
        """Molecular dynamics on model ``m`` (see :meth:`Session.dynamics`).  A design
        is run in its receptor, as minimizing one is."""
        constrained = kw.get("fixed") is not None or kw.get("tethered") is not None
        if self.receptor(m) is not None and not constrained:
            raise ValueError("a design in a receptor cannot be run yet: minimize it, or "
                             "open the complex itself")  # fmt: skip
        if getattr(self.models[m], "membrane", None) is not None:
            raise ValueError("a built membrane is run where it was built: Build | Membrane "
                             "Builder, Run")  # fmt: skip
        protonated = _protonate_if_bare(self.session(m), m)
        out = _merge_prepared(self.session(m).dynamics(mode=mode, path=path, **kw),
                              protonated, m)  # fmt: skip
        if "path" in out:
            out["path"] = _split_path(out["path"], [(m, None)])
        return out

    def binding_sites(self, m: int, **settings) -> dict:
        """The binding sites of model ``m``'s trajectory (:meth:`Session.binding_sites`),
        as a model of their own: a sphere at each site, numbered as the report lists
        them, with the density they were found in as a map that is shown and hidden
        with it.  Each run adds one, so the same trajectory can be read with different
        settings and the results kept side by side; ``"added"`` is the new model, or
        nothing where no site was found."""
        report, density = self.session(m).binding_sites(**settings)
        report["of"] = m
        if not report["sites"]:
            return {**report, "added": [], **self.listing()}
        n = 1 + sum(1 for x in self.models if x.sites is not None)
        name = f"sites {n} of {self.models[m].name}"
        centres = np.array([s["center"] for s in report["sites"]], float)
        session = sphere_session(centres, np.full(len(centres), 1.2), ["SIT"] * len(centres),
                                 SITE_COLORS[(n - 1) % len(SITE_COLORS)], title=name)  # fmt: skip
        density.of, density.name = len(self.models), name
        self.maps.append(density)
        report["map"] = len(self.maps) - 1
        self.models.append(Model(name, lambda: session, group="binding sites", sites=report,
                                 _session=session))  # fmt: skip
        return {**report, "added": [len(self.models) - 1], **self.listing()}

    def gbsa(self, m: int, model: str = "GBn2", salt: float = 0.0, frame: int = 0,
             all_frames: bool = False, stride: int = 1) -> dict:  # fmt: skip
        """MM/GBSA binding energy of model ``m``'s ligand (see :meth:`Session.gbsa`).
        A design with a receptor is scored in it, as it is minimized in it: the
        receptor's atoms that count (:meth:`_receptor_atoms`) and the design appended,
        the design being the ligand; the force field of that pair is kept between
        calls, as Minimize keeps it."""
        from ..gbsa import gbsa
        from .edit import parameterize
        from .session import _gbsa_report

        if self.receptor(m) is None:
            protonated = _protonate_if_bare(self.session(m), m)
            out = self.session(m).gbsa(model=model, salt=salt, frame=frame,
                                       all_frames=all_frames, stride=stride)  # fmt: skip
            return _merge_prepared(out, protonated, m)
        design = self.session(m)
        r = self.receptor(m)
        protonated = _protonate_if_bare(self.session(r), r)
        r, keep, pos = self._receptor_atoms(m, frame)
        rec = self.session(r)
        s = rec.system.clone(keep)
        s.positions = pos[keep]
        n0 = s.natoms
        s.append(design.system.clone())
        ligand = np.arange(n0, s.natoms)
        key = (r, getattr(rec, "topo_version", 0), keep.tobytes(),
               getattr(design, "topo_version", 0), self.ligandff, self.charge_model)  # fmt: skip
        cached = getattr(design, "_in_receptor", None)
        if cached is None or cached[0] != key:
            design._in_receptor = (key, parameterize(s, ligandff=self.ligandff,
                                                     charge_model=self.charge_model))  # fmt: skip
        p = design._in_receptor[1]
        order = np.asarray(p.atoms["view_index"], dtype=np.int64)
        p.positions = np.asarray(s.positions)[order]
        back = np.full(s.natoms, -1, dtype=np.int64)
        back[order] = np.arange(len(order))
        with design._lock:
            got = gbsa(p, ligand=back[ligand], model=model, salt=salt, box=np.zeros((3, 3)))
        out = _gbsa_report(got, [frame], model, salt)
        out["receptor"] = self.models[r].name
        if protonated:
            out["protonated"] = protonated
        return out

    def minimize_design(self, m: int, mode: str = "both", path: bool = False,
                        restraint: float = 10.0, rem: bool = False,
                        solvent: str = "rf", pocket: float = POCKET,
                        rest: str = "frozen") -> dict:  # fmt: skip
        """Minimize design ``m`` in its receptor: ``mode`` both (it and its pocket free),
        all (nothing held), ligand (it alone), pocket (the pocket alone) or protein (all
        but it); ``pocket``, the distance defining the pocket; the rest frozen, hydrogens
        too, or with ``rest`` "springs" its heavy atoms held by ``restraint``
        (kcal/mol/A^2) springs; ``rem``: soft first (boonza.rem).
        Only the design keeps its new positions: the receptor is every design's.  A
        receptor without hydrogens (a PDB entry) gets them first, as Add / Adjust H adds
        them: an edit of it, undone with Undo."""
        from .edit import minimize, parameterize

        design = self.session(m)
        design._editable()
        r = self.receptor(m)
        protonated = _protonate_if_bare(self.session(r), r) if r is not None else None
        r, keep, pos = self._receptor_atoms(m)
        rec = self.session(r)
        s = rec.system.clone(keep)
        s.positions = pos[keep]
        n0 = s.natoms
        s.append(design.system.clone())
        ligand = np.arange(n0, s.natoms)
        lig = "index " + " ".join(map(str, ligand.tolist()))
        site = s.select(
            f"(same residue as ((protein or nucleic) and within {pocket:g} of ({lig})))"
        ).ids
        free = {"both": np.union1d(ligand, site), "all": np.arange(s.natoms), "ligand": ligand,
                "pocket": site, "protein": np.arange(n0)}.get(mode)  # fmt: skip
        if free is None:
            raise ValueError(f"mode is both, all, ligand, pocket or protein, not {mode!r}")
        if not len(free):
            raise ValueError(
                f"nothing to move: no pocket residues within {pocket:g} A of the design"
            )
        if rest not in ("frozen", "springs"):
            raise ValueError(f"rest is frozen or springs, not {rest!r}")
        # the rest does not move; or its heavy atoms are on springs, its hydrogens free
        frozen = np.setdiff1d(np.arange(s.natoms), free) if rest == "frozen" else None
        heavy = np.flatnonzero(np.asarray(s.atoms["anum"]) > 1)
        held = [] if rest == "frozen" else np.setdiff1d(heavy, free)
        key = (r, getattr(rec, "topo_version", 0), keep.tobytes(),
               getattr(design, "topo_version", 0), self.ligandff, self.charge_model)  # fmt: skip
        cached = getattr(design, "_in_receptor", None)
        if cached is None or cached[0] != key:
            design._in_receptor = (key, parameterize(s, ligandff=self.ligandff,
                                                     charge_model=self.charge_model))  # fmt: skip
        p = design._in_receptor[1]
        p.positions = np.asarray(s.positions)[np.asarray(p.atoms["view_index"])]
        with design._lock:
            report = minimize(s, restraint=restraint, fixed=[], tethered=held, parameterized=p,
                              path=path, rem=rem, solvent=solvent, frozen=frozen)  # fmt: skip
            design._remember()
            design.system.positions = np.asarray(s.positions)[n0:]
            out = {**design._changed(topology=False), **report, "mobile": mode,
                   "receptor": self.models[r].name}  # fmt: skip
        if protonated:
            out["protonated"] = protonated
        if "path" in out:
            out["path"] = _split_path(out["path"], [(m, n0), (r, keep)], n0)
        return out

    def series_sdf(self, group: str) -> str:
        """Series ``group`` as SDF text: a record per member, titled with its name, with
        the series, its SMILES, the fields it was opened with and its note as fields."""
        import tempfile

        from ..io.sdf import save_sdf

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "series.sdf"
            for n, k in enumerate(self.series(group)):
                s = self.session(k).system.clone()
                if not s.ncts:
                    s.add_ct()
                smiles = [x["smiles"] for x in self.session(k).smiles(range(s.natoms))]
                fields = {"series": group, "SMILES": ".".join(x for x in smiles if x)}
                fields |= {c: v for c, v in self.models[k].row.items()
                           if c not in ("series", "SMILES", "note") and v is not None}  # fmt: skip
                if self.models[k].row.get("note"):
                    fields["note"] = self.models[k].row["note"]
                for c in range(s.ncts):
                    s._ct_names[c] = self.models[k].name
                    s._ct_props[c] = dict(fields)
                save_sdf(s, path, append=n > 0)
            return path.read_text(encoding="utf-8")

    def series_report(self, group: str, ph: float = PH) -> str:
        """Series ``group`` as one self-contained HTML page: every design's
        physicochemical, lipophilicity (logD at ``ph``), solubility, absorption and
        druglikeness properties, the BOILED-Egg, and a 2D drawing each, with the data
        fields each design was opened with shown beside them.  Everything else is
        computed here from the structures; nothing is sent anywhere."""
        from . import admet

        designs, fields = [], []
        for k in self.series(group):
            session = self.session(k)
            mol = _rdkit_mol(session.system)
            # what the design was opened with (an SDF's data fields), beside what is
            # computed: the same fields series_sdf writes back, the note in its own place
            fields.append({c: v for c, v in self.models[k].row.items()
                           if c not in ("series", "SMILES", "note") and v is not None})  # fmt: skip
            props = {}
            if mol is not None:
                try:
                    props = admet.properties(mol, ph, measured_pka(self.models[k].row))
                except Exception as exc:  # named in the page rather than failing the run
                    props = {"caveats": [f"its properties could not be computed: {exc}"]}
            smiles = ".".join(
                x for x in (y["smiles"] for y in session.smiles(range(session.system.natoms))) if x
            )
            designs.append((self.models[k].name, smiles, self.models[k].row.get("note", ""),
                            props, mol))  # fmt: skip
        return admet.report_html(designs, group, ph, title=f"{group} - {self.title}"
                                 if self.title else group, fields=fields)  # fmt: skip

    def save_series_report(self, group: str, path, ph: float = PH) -> str:
        """:meth:`series_report` written to ``path`` (``.html``); the path written."""
        path = Path(path).expanduser()
        if path.suffix.lower() not in (".html", ".htm"):
            path = path.with_suffix(".html")
        path.write_text(self.series_report(group, ph), encoding="utf-8")
        return str(path)

    def save_series(self, group: str, path) -> str:
        path = Path(path).expanduser()
        if path.suffix.lower() != ".sdf":
            raise ValueError("a series is saved as SDF (a .sdf path)")
        path.write_text(self.series_sdf(group), encoding="utf-8")
        return str(path)

    def close(self, m: int) -> None:
        """Close a model; indices stay as they are (the page keys models by them)."""
        if not 0 <= m < len(self.models):
            raise IndexError(f"model {m} of {len(self.models)}")
        self.models[m].closed = True
        self.models[m]._session = None
        for x in self.maps:  # a result's density goes with it
            if x.of == m and not x.closed:
                x.close()


def _protonate_if_bare(session: Session, m: int | None) -> dict | None:
    """Hydrogens for a model without them (a PDB entry: its protein has none, though a
    ligand placed in it may), before a minimization: as Add / Adjust H adds them
    (Session.edit protonate), undone with Undo; what was done, for the page to reload
    model ``m`` and say so."""
    if m is None:
        return None
    s = session.system
    polymer = s.select("protein or nucleic").ids
    anum = np.asarray(s.atoms["anum"])
    if (anum[polymer] == 1).any() if len(polymer) else (anum == 1).any():
        return None
    return _prepared(session.edit("protonate"), m)


def _prepared(report: dict, m: int) -> dict:
    """What preparing model ``m`` did (boonza.viewer.edit.prepare), for the page."""
    return {"m": m, "hydrogens": int(report.get("hydrogens", 0))
            + int(report.get("ligand_hydrogens", 0)),
            "incomplete": report.get("incomplete", []),
            "backbone": report.get("backbone", []), "rebuilt": report.get("rebuilt", []),
            "ligand_charges": report.get("ligand_charges", [])}  # fmt: skip


def _merge_prepared(out: dict, protonated: dict | None, m: int) -> dict:
    """``out`` of a minimize or dynamics with ``protonated`` (done before it) or what
    the session prepared itself (``out["prepared"]``) as ``out["protonated"]``."""
    prepared = out.pop("prepared", None)
    if protonated or prepared:
        out["protonated"] = protonated or _prepared(prepared, m)
    return out


def _membrane_frame(shape: str, built, protein=None):
    """How a built membrane goes from its box to where Membrane Builder's guides
    drew it, as (turn, shift) for ``x @ turn.T + shift``: a bilayer's midplane at
    z = 0, a vesicle's or a tube's wall through the origin with its outside up
    (+z), and a tube lying along x.  With ``protein`` (the beads that were put in,
    one copy) it is exactly where that was: the builder only centers it in x and y."""
    cell = np.diag(np.asarray(built.cell, float))
    turn = np.eye(3)
    if shape == "tube":  # built along z with its first protein out along +x
        turn = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    if protein is not None:
        n = len(protein.positions)
        there = np.asarray(built.positions, float)[:n] @ turn.T
        return turn, (np.asarray(protein.positions, float) - there).mean(0)
    center = (cell / 2) @ turn.T
    if shape in ("vesicle", "tube"):
        center[2] += float(built.membrane["radius"])
    return turn, -center


def _split_path(path: dict, parts, n0: int = 0) -> dict:
    """A minimization's path (edit.MinimizationPath) by model: ``parts`` is
    [(model, where)], where None (every atom is the model's), an int (the atoms from
    there on, as the model's 0, 1 ...) or an array (atoms before ``n0``: the model's
    atoms of that array)."""
    atoms = np.asarray(path["atoms"], np.int64)
    frames = [np.asarray(f, np.float32).reshape(-1, 3) for f in path["frames"]]
    models = []
    for m, where in parts:
        if where is None:
            take, ids = np.ones(len(atoms), bool), atoms
        elif isinstance(where, int):
            take = atoms >= where
            ids = atoms[take] - where
        else:
            take = atoms < n0
            ids = np.asarray(where)[atoms[take]]
        if take.any():
            models.append({"m": m, "atoms": ids.tolist(),
                           "frames": [f[take].ravel().tolist() for f in frames]})  # fmt: skip
    return {"iterations": path["iterations"], "energy": path["energy"],
            "stages": path.get("stages", []), "models": models}  # fmt: skip


# --- reading -------------------------------------------------------------------


def is_pdb_id(text: str) -> bool:
    """Four characters, a digit first (1IRK): what RCSB names an entry."""
    return re.fullmatch(r"[0-9][A-Za-z0-9]{3}", text.strip()) is not None


def fetch_pdb(code: str, folder=None) -> Path:
    """A PDB entry's mmCIF in ``folder`` (default the current one), downloaded from
    RCSB unless it is there already."""
    import urllib.request

    code = code.strip().upper()
    if not is_pdb_id(code):
        raise ValueError(f"{code!r} is not a PDB ID (four characters, e.g. 1IRK)")
    path = Path(folder or Path.cwd()) / f"{code}.cif"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{code}.cif"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                path.write_bytes(r.read())
        except Exception as e:
            raise ValueError(f"could not download {code}: {e}") from e
    return path


def _session(path, trajectory=None, coordinates=None, **kwargs) -> Session:
    import boonza

    path = Path(path)
    s = boonza.load(path, coordinates=coordinates) if coordinates else boonza.load(path)
    traj = boonza.open_trajectory(trajectory, s) if trajectory else None
    session = Session(s, traj, title=path.name, **kwargs)
    session.path = path
    return session


def site_frames(path):
    """(centres, MD frame of each) of boonza cavity's sites_<rank>.pdb, which holds every
    frame's site of one pocket, one residue number per frame."""
    xyz, frame = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            frame.append(int(line[22:26]))
    return np.array(xyz, float).reshape(-1, 3), np.array(frame, int)


def points(path, residue: int | None = None):
    """Centres, radii and residue names of the atoms of a PQR or PDB file of spheres
    (fpocket's and boonza's sites), all of them or one residue number's."""
    xyz, radii, names = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if residue is not None and int(line[22:26]) != residue:
            continue
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        rest = line[54:].split()
        # PQR: charge and radius after the coordinates; PDB: occupancy, B-factor
        radii.append(float(rest[1]) if path.suffix == ".pqr" and len(rest) >= 2 else np.nan)
        names.append(line[17:20].strip())
    return np.array(xyz, float).reshape(-1, 3), np.array(radii, float), names


def sphere_session(xyz, radii, names, color: str, title: str = "",
                   resids=None) -> Session:  # fmt: skip
    """Spheres as a model: one atom each, no bonds, drawn at their own radii.

    ``resids``: a residue number per sphere, where the file groups them -- boonza cavity's
    sites_<rank>.pdb numbers a pocket's spheres by the MD frame they come from, so passing
    them through keeps each frame selectable.  By default each sphere is its own residue.
    """
    from ..system import System

    n = len(xyz)
    s = System.from_arrays(np.asarray(xyz, float), names=["X"] * n, anum=np.zeros(n, int),
                           resnames=names or ["PNT"] * n,
                           resids=np.arange(1, n + 1) if resids is None
                           else np.asarray(resids, int))  # fmt: skip
    reps = [{"sel": "all", "style": "spheres", "color": color}]
    return Session(s, title=title, reps=reps, radii=radii, cg=False)


def from_session(path) -> Viewer:
    """A session saved by :meth:`Viewer.save_session`: its models as they were, and
    the page's state (``Viewer.page``) for the page to put back."""
    import atexit
    import shutil
    import tempfile
    import zipfile

    import boonza

    path = Path(path).expanduser()
    tmp = Path(tempfile.mkdtemp(prefix="boonza-view-"))
    atexit.register(shutil.rmtree, tmp, True)
    with zipfile.ZipFile(path) as z:
        spec = json.loads(z.read("session.json"))
        if spec.get("format") != "boonza view session":
            raise ValueError(f"{path}: not a boonza view session")
        z.extractall(tmp)
    models = []
    for e in spec["models"]:

        def load(e=e):
            s = boonza.load(tmp / e["file"])
            traj = None
            if e.get("trajectory"):
                if not Path(e["trajectory"]).exists():
                    raise FileNotFoundError(f"the session's trajectory {e['trajectory']} is gone")
                full = s if e.get("atoms") is None else None
                if full is None:
                    raise ValueError(
                        "a session of part of a trajectory's atoms is not supported yet"
                    )
                traj = boonza.open_trajectory(e["trajectory"], s)
            g = e.get("glue") or {}
            session = Session(s, traj, title=e.get("title", ""), ligand=e.get("ligand"),
                              carbon=e.get("carbon", "green"), reps=e.get("reps"),
                              radii=e.get("radii"), cg=e.get("cg"), whole=g.get("whole"),
                              center=g.get("center"), fit=g.get("fit"))  # fmt: skip
            session.path = path.with_name(f"{path.stem}_{e['name']}")
            return session

        models.append(Model(e["name"], load, group=e.get("group", ""), shown=e.get("shown", True),
                            row=e.get("row", {}), label=e.get("label", "")))  # fmt: skip
    # a design's receptor, by its old index: now where that model is in the list
    where = {e["index"]: k for k, e in enumerate(spec["models"])}
    for m, e in zip(models, spec["models"], strict=True):
        m.receptor = where.get(e.get("receptor"))
    v = Viewer(models, title=spec.get("title") or path.name, columns=spec.get("columns", ()))
    # the page keys its state by the models' old indices: now 0, 1, 2 ... in order
    page = spec.get("page") or {}
    page["indices"] = [e["index"] for e in spec["models"]]
    from .maps import Map

    for e in spec.get("maps", []):  # (none in a session saved before maps)
        v.maps.append(Map(e["name"], np.load(tmp / e["file"]), np.array(e["origin"], float),
                          np.array(e["delta"], float), path=e.get("path", ""),
                          unit=e.get("unit", "")))  # fmt: skip
    page["mapIndices"] = [e["index"] for e in spec.get("maps", [])]
    v.page = page
    return v


def from_paths(paths, merge: bool = False, fit: str = "", scaffold=None, cg_frames: bool = False,
               around=None, frames: dict | None = None, **kwargs) -> Viewer:  # fmt: skip
    """Files (a model each), folders (see the module docstring) and saved sessions
    (.bview), in order.  A trajectory is not a model: it is the frames of the
    structure file before it, read with ``frames`` (a Session's ``whole``, ``center``,
    ``glue`` and ``fit``)."""
    paths = [Path(p) for p in paths]
    if len(paths) == 1 and paths[0].suffix == ".bview":
        return from_session(paths[0])
    if len(paths) == 1 and paths[0].is_dir():
        return from_folder(paths[0], merge=merge, fit=fit, scaffold=scaffold, cg_frames=cg_frames)
    from .maps import extent_of_files, is_map, load_maps

    models, columns, maps = [], [], []
    if around is None and any(p.suffix.lower() == ".mtz" for p in paths):
        around = extent_of_files(paths)  # an MTZ's maps cover the structure beside them
    from ..trajectory import is_trajectory

    alone = None  # the last path's model and file, when it is one structure: a trajectory's
    for p in paths:
        before, alone = alone, None
        if p.is_file() and is_map(p):
            maps += load_maps(p, around)
            alone = before  # a map between a structure and its trajectory changes nothing
        elif p.exists() and is_trajectory(p):
            if before is None:
                raise ValueError(f"{p.name} is a trajectory: it goes right after the one "
                                 "structure file it is of")  # fmt: skip
            k, structure = before
            how = {**kwargs, **(frames or {})}
            load = lambda s=structure, t=p, how=how: _session(s, t, **how)  # noqa: E731
            models[k] = Model(structure.name, load, group="files")
        elif p.is_dir():
            v = from_folder(p, merge=merge, fit=fit, scaffold=scaffold, cg_frames=cg_frames)
            for m in v.models:
                m.group = m.group or p.name
            models += v.models
            columns += [c for c in v.columns if c not in columns]
        elif not p.exists():
            raise FileNotFoundError(p)
        elif members := _series_members(p, {m.group for m in models}):
            models += members
        elif members := _structure_members(p):
            models += members
        else:
            models.append(Model(p.name, lambda p=p: _session(p, **kwargs), group="files"))
            alone = len(models) - 1, p
    title = " + ".join(p.name for p in paths)
    v = Viewer(models, title=title, columns=columns)
    v.maps = maps
    return v


def _rdkit_mol(system):
    """A system as an RDKit molecule, or None where RDKit will not have it (a
    half-built design, a metal its valence rules reject)."""
    from ..chem import remove_hs, to_rdkit

    try:  # hydrogens implicit, as the descriptors count them (a C-OH is not rotatable)
        return remove_hs(to_rdkit(system, sanitize=True, implicit_hydrogens=True))
    except Exception:
        return None


def measured_pka(row) -> dict:
    """The pKa values measured for one design, out of its own fields: ``pka_acid`` and
    ``pka_base``, each one value or several separated by commas.  ``{}`` when it has
    none, which is the usual case.

    A measured pKa is the single biggest thing that improves a design's logD, since the
    table in :mod:`boonza.viewer.admet` has only one value per functional class.  An
    unreadable value is ignored rather than failing the design: the rest of its
    properties are still worth having."""
    out: dict[str, list[float]] = {}
    for kind in ("acid", "base"):
        text = (row or {}).get(f"pka_{kind}")
        if text is None or text == "":
            continue
        values = []
        for part in str(text).replace(";", ",").split(","):
            try:
                values.append(float(part.strip()))
            except ValueError:
                continue
        if values:
            out[kind] = values
    return out


def _properties(system, ph: float = PH, measured=None) -> dict:
    """What a series' table computes for each design: the columns worth ranking
    designs by, out of everything :mod:`boonza.viewer.admet` works out."""
    from . import admet

    mol = _rdkit_mol(system)
    if mol is None:
        return {}
    try:
        full = admet.properties(mol, ph, measured)
    except Exception:  # one odd design must not empty the whole table
        return {}
    return {c: full[c] for c in admet.TABLE_COLUMNS if c in full}


def _structure_members(path) -> list[Model]:
    """An MAE file of more than one structure (poses, a library): a model per
    structure, grouped under the file's name.  One structure, however many cts
    it is made of: none, and it opens as a file like any other."""
    from ..io import _format
    from ..io.mae import iter_mae

    if _format(path, None) not in (".mae", ".cms"):
        return []
    systems = list(iter_mae(path))
    if len(systems) < 2:
        return []
    out = []
    for k, s in enumerate(systems):
        name = next((n for n in s._ct_names if n), "") or f"structure {k + 1}"
        session = Session(s, title=name)
        out.append(Model(name, lambda x=session: x, group=path.name, _session=session))
    return out


def _series_members(path, taken=()) -> list[Model]:
    """An SDF of more than one molecule: a model per record, as a series.  One a
    series was saved as (every record has its ``series`` field) is that series
    again; any other is the next series not in ``taken``.  One record: none."""
    if path.suffix.lower() != ".sdf":
        return []
    from ..io.sdf import load_sdf

    s = load_sdf(path)
    saved = s.ncts > 0 and all("series" in s.ct(c).keys() for c in range(s.ncts))
    if not saved and s.ncts < 2:
        return []
    group = None
    if not saved:
        group = next(f"series {k}" for k in range(1, len(taken) + 2)
                     if f"series {k}" not in taken)  # fmt: skip
    reps = [{"sel": "all", "style": "ballstick", "color": "element"}]
    out = []
    for c in range(s.ncts):
        name = s._ct_names[c] or f"design {c + 1}"
        session = Session(s.clone(s.ct_atoms(c)), title=name, reps=reps)
        props = s.ct(c)
        # every data field, for the series' table (the series is the group itself)
        row = {k: props[k] for k in props.keys() if k != "series"}
        if "note" in row:
            row["note"] = str(row["note"])
        out.append(Model(name, lambda x=session: x, group=group or str(props["series"]),
                         row=row, _session=session))  # fmt: skip
    return out


def from_folder(d, merge: bool = False, fit: str = "", scaffold=None,
                cg_frames: bool = False) -> Viewer:  # fmt: skip
    """What a folder holds: a view.json, or the output of modes, triage or cavity."""
    d = Path(d)
    if (d / "view.json").is_file():
        return from_manifest(d / "view.json")
    if (d / "modes.csv").is_file() and (d / "structures").is_dir():
        return from_modes(d)
    if (d / "summary.csv").is_file() and (d / "structures").is_dir():
        return from_triage(d, merge=merge, fit=fit, scaffold=scaffold)
    if (d / "pockets.csv").is_file() and (d / "sites.pqr").is_file():
        return from_cavity(d, cg_frames=cg_frames)
    if (d / "ligands.csv").is_file() and (d / "edges").is_dir():
        return from_fep(d)
    raise ValueError(f"{d}: not a folder boonza view knows (a view.json, or the output of "
                     "boonza modes, triage, cavity or fep)")  # fmt: skip


def from_fep(d) -> Viewer:
    """boonza fep: the receptor the complex legs were built in, and the ligands as a
    series, a row each with its fields -- those boonza fep result added (FEP_dG,
    FEP_KD_nM ...) once it has run, the SDF's own before."""
    d = Path(d)
    ligands = next((f for f in (d / "results_ligands.sdf", d / "ligands.sdf") if f.is_file()),
                   None)  # fmt: skip
    if ligands is None:
        raise ValueError(f"{d}: no ligands.sdf (prepared before boonza fep kept it); "
                         "'boonza fep result DIR --ligands SDF' writes "
                         "results_ligands.sdf")  # fmt: skip
    from ..fep.prep import RECEPTOR_FORMATS

    receptor = next((d / f"{stem}{s}" for stem in ("receptor", "receptor_rem")
                     for s in RECEPTOR_FORMATS if (d / f"{stem}{s}").is_file()), None)  # fmt: skip
    v = from_paths([receptor, ligands] if receptor else [ligands])
    v.title = d.name
    return v


def _rows(path, key: str) -> dict:
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def _number(v):
    """CSV text as a number where it is one, for sorting the table.

    A value that is not finite becomes None.  boonza triage leaves a metric it
    could not measure as the text ``nan`` -- a run that detached has no dRMSD
    against its own first frame -- and JSON has no NaN: ``json.dumps`` writes a
    bare ``NaN`` token, which a browser's ``JSON.parse`` refuses.  It refuses
    the whole body, so one such cell and not one model in the response loads.
    None is ``null``, which the page shows as an empty cell, the same as the
    blank cell this already skips.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if not math.isfinite(f):
        return None
    return int(f) if f.is_integer() and "." not in str(v) else round(f, 3)


def from_manifest(path) -> Viewer:
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    here = path.parent
    models = []
    for k, m in enumerate(spec.get("models", [])):
        if "file" not in m:
            raise ValueError(f"{path}: model {k} has no file")
        f = here / m["file"]
        name = m.get("name") or Path(m["file"]).name
        if m.get("spheres"):

            def load(f=f, m=m, name=name):
                xyz, r, names = points(f, m.get("residue"))
                r = np.where(np.isfinite(r), r, m.get("radius", 1.0))
                if "radii" in m:
                    r = np.asarray(m["radii"], float)
                return sphere_session(xyz, r, names, m.get("color", "gray"), name)
        else:

            def load(f=f, m=m):
                kw = {k: m[k] for k in ("ligand", "carbon", "reps", "numbers") if m.get(k)}
                traj = here / m["trajectory"] if m.get("trajectory") else None
                coords = here / m["coordinates"] if m.get("coordinates") else None
                return _session(f, traj, coords, **kw)

        models.append(Model(name, load, group=m.get("group", ""), shown=m.get("shown", True),
                            row={c: _number(v) for c, v in m.get("row", {}).items()},
                            label=m.get("label", "")))  # fmt: skip
    return Viewer(models, title=spec.get("title", here.name), columns=spec.get("columns", ()),
                  align=spec.get("align"))  # fmt: skip


MODE_FILE = re.compile(r"mode(\d+)_n(\d+)_(.+)_pose\.[^.]+(\.gz|\.bz2)?$")
#: columns of boonza triage's summary worth a glance in the table
RUN_COLUMNS = ("drifted", "population", "late_population", "n_poses", "settled", "outcome")


def from_modes(d) -> Viewer:
    """boonza modes: the medoid pose of each mode, biggest first, the first shown;
    the ligand is the one boonza modes drew (modes.json)."""
    d = Path(d)
    rows = _rows(d / "modes.csv", "run")
    f = d / "modes.json"
    ligand = (
        json.loads(f.read_text(encoding="utf-8")).get("ligandsel")
        if f.is_file()
        else _triage_ligand(d)
    )
    total = len(rows) or 1
    found = []
    for f in (d / "structures").iterdir():
        m = MODE_FILE.match(f.name)
        if m:
            found.append((int(m.group(1)), int(m.group(2)), m.group(3), f))
    if not found:
        raise ValueError(f"{d / 'structures'}: no mode*_pose files")
    models = []
    for k, (n, count, run, f) in enumerate(sorted(found)):
        row = {"mode": n, "runs": count, "share": round(count / total, 3), "run": run}
        r = rows.get(run, {})
        row.update({c: _number(r[c]) for c in ("mode_spread", *RUN_COLUMNS) if r.get(c, "") != ""})
        colour = MODE_COLOURS[k % len(MODE_COLOURS)]
        models.append(Model(f"mode {n}", lambda f=f, c=colour: _session(f, carbon=c, ligand=ligand),
                            group="modes", shown=k == 0, row=row))  # fmt: skip
    columns = ["mode", "runs", "share", "run"]
    columns += [c for c in ("mode_spread", *RUN_COLUMNS) if any(c in m.row for m in models)]
    return Viewer(models, title=f"{d.name}: {len(models)} modes", columns=columns)


def _triage_ligand(d) -> str | None:
    f = Path(d) / "triage.json"
    return json.loads(f.read_text(encoding="utf-8")).get("ligandsel") if f.is_file() else None


#: how a merged part is named, so a residue reads POS36 rather than the ligand's
#: own name run together with the number (LIG2 + 36 reads "LIG236")
MERGED_RESNAME = "POS"


def merge_poses(files, ligand: str, rows=None, names=None, fit: str = "protein and name CA",
                scaffold=None):  # fmt: skip
    """One System holding every file's ligand on the first file's protein.

    A set of runs of one system is a model each, and a page loads them one at a
    time: fine for a handful, hopeless for a thousand.  Merged, the whole set
    arrives in one request -- and because every column of ``rows`` is written on
    to that part's atoms as a property, and the selection language resolves any
    scalar atom property as a keyword, the set can then be narrowed by what each
    run did: ``(chain L) and drifted < 1.5``.

    Each file is superposed on the first by alpha carbons, paired in order: the
    runs of one system have the same topology, which makes the pairing exact and
    avoids the pruning that sequence matching with a cutoff can fail at.  Only
    the ligand is kept, as one residue named :data:`MERGED_RESNAME` numbered by
    position, so ``pose 36`` and the residue POS36 are the same thing.  Every
    part also records where it came from in a ``source`` property, which the
    page offers to open.

    ``rows`` maps a file to its metrics; a value that is not a finite number
    becomes nan, which fails every comparison, so a part that was not measured
    stays out of a cutoff rather than passing it as zero.

    ``fit`` is what the superposition pairs, and the whole protein is the wrong
    answer for a protein of several domains: the domains are fitted against each
    other and the one holding the ligand lands somewhere different for every
    part.  On 504 SHP1 predictions a whole-chain fit put the catalytic cysteine
    up to 27 A apart between poses, which looks exactly like ligands scattered
    over the protein; fitting the PTP domain alone (0.4-0.8 A backbone RMSD)
    brought 99% of them within 10 A of it.  Give the domain.

    ``scaffold`` is the protein to show the parts on, an experimental apo
    structure for instance.  Without it the first part's own protein is used,
    which is only sound when every part predicts the same protein -- those 504
    predictions differ by 16-20 A over the whole chain however well the domain
    fits, so the protein on screen is otherwise one arbitrary prediction.
    """
    from .. import load, superpose

    files = list(files)
    if not files:
        raise ValueError("no files to merge")
    rows = rows or {}
    names = list(names or [str(f) for f in files])
    metrics = sorted({k for r in rows.values() for k in r})

    base = load(str(scaffold)) if scaffold else load(str(files[0]))
    out = base.clone(f"not ({ligand}) and not water")
    spans = []
    for k, f in enumerate(files):
        s = base if (k == 0 and not scaffold) else load(str(f))
        if k or scaffold:  # with a scaffold of its own, no part is already in its frame
            superpose(s, base, sel=fit, match="order", cutoff=None)
        part = s.clone(ligand)
        for ch in part.chains:
            ch.name = "L"
        for r in part.residues:
            r.name = MERGED_RESNAME
            r.resid = k + 1
        start = out.natoms
        out.append(part)
        spans.append((start, out.natoms, rows.get(names[k]), str(f)))

    cols = {c: np.full(out.natoms, np.nan) for c in (*metrics, "pose")}
    source = np.full(out.natoms, "", dtype=object)
    for k, (lo, hi, row, path) in enumerate(spans, start=1):
        cols["pose"][lo:hi] = k
        source[lo:hi] = path
        for c in metrics:
            v = _number((row or {}).get(c, ""))
            cols[c][lo:hi] = v if isinstance(v, (int, float)) and v is not None else np.nan
    for c, v in cols.items():
        out.atoms[c] = v
    out.atoms["source"] = np.array([str(x) for x in source])
    # the page serialises bfactor into its topology, where a nan would be a bare
    # NaN token; these two carry a metric under names every other tool knows
    for prop, c in (("bfactor", "drifted"), ("occupancy", "settled")):
        if c in cols:
            out.atoms[prop] = np.nan_to_num(cols[c], nan=0.0)
    return out, metrics


def from_triage(d, merge: bool = False, fit: str = "", scaffold=None) -> Viewer:
    """boonza triage: each run's pose, in summary order, fitted on the first.

    ``merge``: one model holding every run's ligand instead of a model a run,
    which is the only way to look at a thousand of them at once.
    """
    d = Path(d)
    rows = _rows(d / "summary.csv", "run")
    ligand = _triage_ligand(d)
    poses = {}
    for f in (d / "structures").iterdir():
        m = re.match(r"(.+)_pose\.[^.]+(\.gz|\.bz2)?$", f.name)
        if m:
            poses[m.group(1)] = f
    order = [r for r in rows if r in poses] + sorted(r for r in poses if r not in rows)
    if not order:
        raise ValueError(f"{d / 'structures'}: no *_pose files")
    if merge:
        sel = ligand or LIGAND

        def one(order=order, sel=sel):
            system, metrics = merge_poses([poses[r] for r in order], sel,
                                          rows={str(poses[r]): rows.get(r, {}) for r in order},
                                          names=[str(poses[r]) for r in order],
                                          fit=fit or "protein and name CA",
                                          scaffold=scaffold)  # fmt: skip
            numbers = [c for c in ("drifted", *RUN_COLUMNS, "pose") if c in system.atoms.props]
            # the parts are residues named POS in chain L by now: the selection that
            # found the ligand in each run (resname LIG, chain B) finds none of them,
            # and nothing of the poses was drawn, picked or offered its source
            sel = f"resname {MERGED_RESNAME}"
            # dicts, as a manifest gives them: a Session keeps `reps` as it is and
            # only the default path builds them out of tuples
            return Session(system, ligand=sel, numbers=numbers, reps=[
                {"sel": "protein or nucleic", "style": "cartoon", "color": "white"},
                {"sel": f"({sel}) and {POLAR}", "style": "sticks", "color": "element/green"},
            ])  # fmt: skip

        model = Model(f"all {len(order)} poses", one, group="poses", shown=True)
        return Viewer([model], title=f"{d.name}: {len(order)} runs merged", columns=["pose"])
    models = []
    for k, run in enumerate(order):
        r = rows.get(run, {})
        row = {"run": run, **{c: _number(r[c]) for c in RUN_COLUMNS if r.get(c, "") != ""}}
        models.append(Model(run, lambda f=poses[run]: _session(f, ligand=ligand),
                            group="runs", shown=k == 0, row=row))  # fmt: skip
    columns = ["run", *(c for c in RUN_COLUMNS if any(c in m.row for m in models))]
    return Viewer(models, title=f"{d.name}: {len(models)} runs", columns=columns, align=ALIGN)


#: radius of a site point drawn from sites_<rank>.pdb, which carries none
SITE_DOT = 0.5
#: pockets.csv columns shown in the table, those the file has, in this order: boonza
#: cavity traj's (its pockets.csv order), then what cavity structure's adds
POCKET_COLUMNS = ("rank", "Vmax", "Vmedian", "p_max", "md_frame", "DCA", "DCC", "LVC", "PVN",
                  "fill", "occupancy", "p", "SiteScore", "score", "volume", "PPc",
                  "MOc")  # fmt: skip


def _pharm_radii(d, k: int) -> dict[int, float]:
    """Hotspot radii of pocket k, from view.pml's ``alter pharm_k and id n, vdw=r``."""
    pml = Path(d) / "view.pml"
    if not pml.is_file():
        return {}
    pat = re.compile(rf"alter pharm_{k} and id (\d+), vdw=([\d.]+)")
    return {int(n): float(r) for n, r in pat.findall(pml.read_text(encoding="utf-8"))}


def _with_ligand(structure, ligand) -> Session:
    """A structure with its ligand from another file appended, as one model (a folder
    written before ligand.json)."""
    import boonza

    s = boonza.load(structure)
    ids = s.append(boonza.load(ligand))
    return Session(s, title=Path(structure).name, ligand=f"index {ids[0]} to {ids[-1]}")


def from_cavity(d, cg_frames: bool = False) -> Viewer:
    """boonza cavity: the protein (or apo structure), its ligand, and each pocket's
    medoid site; pharmacophore hotspots, the holo structure and each pocket's
    coarse-grained protein and probes in its medoid's MD frame (frame_K_mdF,
    probes_K_mdF, grouped together as "frame K") are listed, off.  ``cg_frames``
    (boonza view --cg-frames) shows the frames and probes from the start.  The
    ligand is in the file ligand.json names: in the structure, it is part of that
    model; in holo, it is a model of its own over the apo protein, and holo is
    off."""
    import json

    d = Path(d)
    rows = _rows(d / "pockets.csv", "rank")
    models = []

    def structure(name, f, shown, **kw):
        models.append(Model(name, lambda: _session(f, **kw), group="structure", shown=shown))

    def first(stem):
        return next((f for f in sorted(d.glob(f"{stem}.*")) if f.suffix != ".json"), None)

    main, holo = first("apo") or first("structure"), first("holo")
    beads = sorted(d.glob("beads.*"))
    lig_file = lig_sel = None
    if (d / "ligand.json").is_file():
        info = json.loads((d / "ligand.json").read_text(encoding="utf-8"))
        lig_file, lig_sel = d / info["file"], info["selection"]
    old = first("ligand") if lig_file is None else None  # written before ligand.json
    if old is not None and holo is None and main is not None:  # the structure's own ligand
        models.append(Model(main.stem, lambda f=main, g=old: _with_ligand(f, g), group="structure"))
        main = None
    elif old is not None:
        lig_file, lig_sel = old, "all"
    with_main = lig_file is not None and lig_file == main
    if main is not None:
        structure(main.stem, main, True, **({"ligand": lig_sel} if with_main else {}))
    if beads:
        structure("beads", beads[0], not models)
    if lig_file is not None and not with_main:
        structure("ligand", lig_file, True, atoms=lig_sel, ligand="all")
    if holo is not None:
        structure("holo", holo, False, **({"ligand": lig_sel} if lig_file == holo else {}))

    pharmacophores, frames = [], []
    pqr = (d / "sites.pqr").read_text(encoding="utf-8")
    ranks = sorted({int(line[22:26]) for line in pqr.splitlines()
                    if line.startswith(("ATOM", "HETATM"))})  # fmt: skip
    for k in ranks:
        colour = POCKET_COLOURS[k - 1] if k <= len(POCKET_COLOURS) else "gray"

        def load(k=k, colour=colour):
            xyz, r, names = points(d / "sites.pqr", k)
            return sphere_session(xyz, np.where(np.isfinite(r), r, 0.5), names, colour,
                                  f"pocket {k}")  # fmt: skip

        r = rows.get(str(k), {})
        row = {c: _number(r[c]) for c in POCKET_COLUMNS if r.get(c, "") != ""}
        row.setdefault("rank", k)
        models.append(Model(f"pocket {k}", load, group="pockets", row=row, label=str(k)))
        pharm = d / f"pharm_{k}.pdb"
        if pharm.is_file():

            def hotspots(f=pharm, k=k):
                xyz, _, names = points(f)
                radius = _pharm_radii(d, k)
                r = np.array([radius.get(n, 1.0) for n in range(1, len(xyz) + 1)])
                s = sphere_session(xyz, r, names, "gray", f"pharmacophore {k}")
                s.reps = [
                    {"sel": f"resname {code}", "style": "spheres", "color": colour}
                    for code, colour in PHARM_COLOURS.items()
                    if code in names
                ]
                return s

            pharmacophores.append(Model(f"pharmacophore {k}", hotspots, group="pharmacophore",
                                        shown=False, row={"rank": k}))  # fmt: skip
        # every frame's site of this pocket, numbered by MD frame, so one frame can be
        # picked out: boonza cavity writes it, and only pocket K's medoid is in sites.pqr
        every = d / f"sites_{k}.pdb"
        if every.is_file():

            def all_frames(f=every, k=k, colour=colour):
                xyz, frame = site_frames(f)
                return sphere_session(xyz, np.full(len(xyz), SITE_DOT), ["FRM"] * len(xyz),
                                      colour, f"sites {k} (every frame)", resids=frame)  # fmt: skip

            frames.append(Model(f"sites {k} (every frame)", all_frames,
                                group=f"frame {k}", shown=False, row={"rank": k}))  # fmt: skip
        # the coarse-grained protein in the MD frame of the pocket's medoid site, and
        # the probe molecules near it then (boonza cavity's report writes them), one
        # group per pocket: "frame K" holds frame_K_mdF and probes_K_mdF
        for stem in ("frame", "probes"):
            found = [f for f in sorted(d.glob(f"{stem}_{k}_md*.*")) if f.suffix != ".json"]
            if found:
                f = found[0]
                md = f.stem.split("_md")[-1]
                # probe molecules are a few beads each: sticks, a colour per probe type
                kw = ({"reps": [{"sel": "all", "style": "sticks", "color": "resname"}]}
                      if stem == "probes" else {})  # fmt: skip
                frames.append(Model(f"{stem} {k} (md frame {md})",
                                    lambda f=f, kw=kw: _session(f, **kw),
                                    group=f"frame {k}", shown=bool(cg_frames),
                                    row={"rank": k}))  # fmt: skip
    models += pharmacophores + frames
    columns = [c for c in POCKET_COLUMNS if any(c in m.row for m in models)]
    return Viewer(models, title=f"{d.name}: {len(ranks)} pockets", columns=columns)
