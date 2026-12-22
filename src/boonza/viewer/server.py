"""The HTTP server between boonza and the page.

The page (``data/viewer``, plain WebGL2, no libraries) only draws.  It asks:

    GET  /api/models          the models, their table rows, groups, what is shown
    GET  /api/topology?m=M    model M's atoms, residues, chains, bonds with orders,
                              DSSP, default representations (JSON, once)
    GET  /api/frame?m=M&i=N   positions of frame N as little-endian float32
    GET  /api/map?i=K         the grid of density map K as little-endian float32 (its
                              shape, origin and steps are in /api/models' "maps")
                              (natoms * 3), after Glue; the cell in X-Box
    GET  /api/ligands       {"ms": "0,1"} -> every ligand of those models, to step through
    GET  /api/ss?m=M&i=N      DSSP (simplified: H, E, C) of frame N
    GET  /api/family?m=M&family=kinase&i=N   the family's well-known segments in model M:
                              {"regions": [[key, name], ...], "domains": [{"chain", "like",
                              "regions": {key: [residue, ...]}}]} (helices from frame N)
    GET  /api/contacts?m=M&i=N   the ligand's polar contacts in frame N
    GET  /api/smiles?m=M&sel=a,b  SMILES of the molecules of those atoms (default: ligands)
    POST /api/select          {"m": M, "sel": text, "frame": N} -> {"ids": [...]}
    POST /api/glue            {"m": M, "whole": bool, "center": sel, "fit": sel}
    POST /api/edit            {"m": M, "op": element|charge|bond|delete|hydrogens|join,
                               "atoms": [...], "value": ..., "hydrogens": bool}
    POST /api/undo, /redo, /save   {"m": M[, "path": file]}
    POST /api/set_positions   {"m": M, "atoms": [...], "xyz": [...]} (atoms moved by mouse)
    POST /api/set_distance, /api/set_angle   {"m": M, "atoms": [...], "value": x}
    POST /api/turn_helix      {"m": M, "atoms": [...], "degrees": x, "slide": A}: the atoms'
                               molecules about their helix's axis, and along it
    POST /api/helix_axis      {"m": M, "atoms": [...]} -> that axis, and the atoms it moves
    POST /api/open            {"path": file or folder} -> the new models; /api/close {"m": M}
    POST /api/build           {"smiles": ..., "centre": [x, y, z]} -> a new model of it; or
                              {"sequence": one-letter codes, "conformation":
                              helix|sheet|extended|polyproline, "centre"} -> a peptide
    POST /api/upload          a file's bytes (its name in X-Filename) -> opened
    POST /api/copy_into       {"m": from, "into": to, "atoms": [...]} -> appended there
    POST /api/clone           {"m": M, "atoms": [...], "frame": N} -> a new model of them
    POST /api/split           {"m": M, "by": chain|molecule, "frame": N} -> a model of each
    POST /api/series          {"m": M, "atoms": [...], "frame": N} -> a new series of designs,
                              its first member a copy of the atoms (a ligand)
    POST /api/series_add      {"m": member} -> a new member of its series, a copy of it
    POST /api/series_join     {"m": M, "group": series, "atoms": [...], "frame": N} -> M's
                              atoms as a copy (whole and free: M itself, moved) as the
                              series' next design; "move": true takes a design out
                              of its own series instead of copying it
    POST /api/series_merge    {"group": series, "into": series} -> group's designs moved
                              into the other
    POST /api/series_split    {"members": [M, ...]} -> those designs of one series as a
                              new series
    POST /api/series_note     {"m": member, "note": text} -> its note ("" removes it)
    POST /api/series_receptor {"group": series, "receptor": M or null} -> what its designs
                              are made against: contacts and Minimize use it
    POST /api/series_properties {"group": series} -> each member's MW, cLogP, TPSA, ...
    POST /api/series_save     {"group": series, "path": file.sdf} -> every member, one SDF
    POST /api/series_download {"group": series} -> the same SDF, as a file
    POST /api/series_report   {"group": series, "ph": 7.4} -> its ADME report, one
                              self-contained HTML page, as a file
    POST /api/series_report_save {"group": series, "path": f.html, "ph": 7.4} -> the
                              same page, written where it says
    POST /api/hbonds          {"m": M, "a": sel, "b": sel or none, "frame": N} -> pairs
    POST /api/download        {"m": M, "fmt": pdb|cif|sdf|mae|dms|gro, "atoms": [...]} -> a file
    POST /api/python          {"code": ..., "m": current, "sel": [...]} -> output, actions
                              (only on 127.0.0.1; every POST carries the page's token)
    POST /api/surface_charges {"m": M} -> the force field's charges for the surface
    POST /api/fetch           {"id": PDB ID} -> downloads it (mmCIF) and opens it
    GET  /api/lipids?model=martini3   the lipids that force field has, each with its beads
    POST /api/membrane_plan   the same body -> {"plan": what building it would come to:
                              the size, each leaflet's protein area, lipid area, lipids}
    POST /api/membrane        {"shape": bilayer|vesicle|tube, "model": martini3|martini2,
                              "upper": {lipid: share}, "lower", "protein": M, "copies",
                              "distance", "size"|"radius"|"length" (nm), ...} ->
                              {"job": J}; done, a new model of that membrane, and
                              "report": what was built
    GET  /api/job?id=J        a long request's state: {"progress": 0..1}, then once
                              {"done": its answer} or an error
    POST /api/membrane_run    {"m": M, "nanoseconds", "temperature", "pressure": bool} ->
                              {"job": J}; done, coarse-grained dynamics of a membrane
                              built here, and the run to play back
    POST /api/align           {"m": mobile, "ref": reference, "method", "sel", "ref_sel",
                               "chain", "ref_chain", "ref_frame"}; method:
                               matchmaker|cealign|superpose|pair
    POST /api/dihedral        {"m": M, "atoms": [a, b, c, d], "side":
                              smaller|larger|b|c} -> angle, the atoms that turn, and
                              "other": the side that did not
    POST /api/set_dihedral    {"m": M, "atoms": [...], "angle": degrees, "side": ...}
    POST /api/dihedral_scan   {"m": M, "atoms": [...], "step": 10, "side": ...} ->
                              energy profiles
    POST /api/minimize        {"m": M, "mode": both|all|ligand|pocket|protein, "pocket": A,
                              "rest": frozen|springs (what the mode does not free),
                              "path": bool, "rem":
                              bool (soft nonbonded interactions first)} -> the
                              energies, and with path how it went step by step; or
                              {"m": M, "mobile": sel, "restraint": kcal/mol/A^2}; a
                              design is minimized in its receptor
    GET  /api/sites_defaults?m=M&ligand=sel  every setting of /api/sites as it stands
                              for model M when not given (the selections worked out for
                              the system, around ``ligand`` when that is given)
    POST /api/sites           {"m": M, "ligand", "align", "receptor": selections,
                              "enrichment", "spacing", "radius", "rank", "shell",
                              "buried", "min_volume", "first", "last", "stride",
                              "interval_ns", "temperature", "hysteresis", "periodic"}
                              -> where the ligand goes over model M's trajectory
                              (boonza.sites): the sites, and their density added to
                              the maps
    POST /api/gbsa            {"m": M, "model": GBn2|OBC2|OBC1|HCT|GBn, "salt": mol/L,
                              "frame": i, "all": bool, "stride": n} -> the ligand's
                              MM/GBSA binding energy (kcal/mol) by term, on the frame
                              shown or over a trajectory; nothing moves

Trajectories stay on the server and are read one frame at a time, so a
viewer started on a cluster node shows long runs through an SSH tunnel
(``ssh -L 8765:localhost:8765 host``) without copying them.
"""

from __future__ import annotations

import errno
import html
import json
import math
import os
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .outputs import Model, Viewer
from .session import Session

STATIC = Path(__file__).parent.parent / "data" / "viewer"
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


#: one request works on the models at a time: numba's default threading layer aborts
#: the process when two threads run its parallel code at once (two models loading)
WORK = threading.RLock()

#: work too long for one request (a browser gives a request about a minute, then reports
#: that loading failed): started by a POST, which answers with its number, and asked
#: after by GET /api/job until it is done.  {number: {"progress", "result" | "error"}}
JOBS: dict = {}


class _Handler(BaseHTTPRequestHandler):
    viewer: Viewer  # set on the subclass made by make_server
    token: str = ""  # every POST carries it: only the page this server wrote can change things
    console = None  # the Python line (None: not offered)
    script = None  # (name, code) the page runs through it once the models are up

    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200, headers=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(_dumps(obj).encode(), "application/json", status)

    def _guard(self, handle) -> None:
        try:
            handle()
        except (ValueError, IndexError, KeyError) as e:  # includes selection errors
            self._json({"error": str(e), **self._where(e)}, 400)
        except FileNotFoundError as e:
            self._json({"error": str(e)}, 404)
        except ConnectionError:  # the page went away (reload, closed tab)
            pass
        except Exception as e:  # shown on the page rather than a dropped connection
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            raise

    def _job(self, work) -> None:
        """Start ``work(progress)`` on a thread of its own and answer with its number.
        It waits its turn at the models like any request; ``progress`` takes a
        fraction, for the page to show."""
        number = secrets.token_hex(8)
        job = JOBS[number] = {"progress": 0.0}

        def report(f):
            job.update(progress=float(f))

        report.stage = lambda s: job.update(stage=str(s))  # what it is at, before a step counts

        def run():
            try:
                with WORK:
                    job["result"] = work(report)
            except (ValueError, IndexError, KeyError, FileNotFoundError) as e:
                job["error"] = str(e)
            except Exception as e:
                job["error"] = f"{type(e).__name__}: {e}"
                raise

        threading.Thread(target=run, daemon=True).start()
        self._json({"job": number})

    def _job_state(self, number: str) -> None:
        job = JOBS.get(number)
        if job is None:
            self._json({"error": "no such job: the viewer was restarted while it ran"}, 404)
        elif "error" in job:
            del JOBS[number]
            self._json({"error": job["error"]}, 400)
        elif "result" in job:
            del JOBS[number]
            self._json({"done": job["result"]})
        else:
            self._json({"progress": job["progress"], "stage": job.get("stage")})

    def _where(self, e) -> dict:
        """The atoms an error is about and the model they are in, when it names them
        (edit.AtomsError: the residues no force field could be made for)."""
        atoms, session = getattr(e, "atoms", None), getattr(e, "session", None)
        if not atoms or session is None:
            return {}
        for m, model in enumerate(self.viewer.models):
            if getattr(model, "_session", None) is session:
                return {"atoms": atoms, "m": m}
        return {}

    def do_GET(self) -> None:
        if not self.path.startswith("/api/"):
            self._guard(self._get)
            return
        if self.path.startswith("/api/job?"):  # asked while the job itself holds WORK
            number = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            self._guard(lambda: self._job_state(number))
            return
        with WORK:
            self._guard(self._get)

    def do_POST(self) -> None:
        with WORK:
            self._guard(self._post)

    def _get(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)

        def arg(name):
            return int(query.get(name, ["0"])[0])

        if url.path == "/api/models":
            self._json(self.viewer.listing())
        elif url.path == "/api/topology":
            self._json(self.viewer.session(arg("m")).topology())
        elif url.path == "/api/frame":
            pos, box = self.viewer.session(arg("m")).frame(arg("i"))
            self._send(pos.tobytes(), "application/octet-stream",
                       headers={"X-Box": json.dumps(box.tolist())})  # fmt: skip
        elif url.path == "/api/sites_defaults":
            ligand = query.get("ligand", [""])[0]
            self._json(self.viewer.session(arg("m")).sites_defaults(ligand or None))
        elif url.path == "/api/map":
            maps = self.viewer.maps
            if not 0 <= arg("i") < len(maps) or maps[arg("i")].closed:
                self._json({"error": f"no map {arg('i')}"}, 404)
            else:
                self._send(maps[arg("i")].data(), "application/octet-stream")
        elif url.path == "/api/lipids":
            model = query.get("model", ["martini3"])[0]
            self._json({"model": model, "lipids": self.viewer.lipids(model)})
        elif url.path == "/api/ss":
            self._json({"ss": self.viewer.session(arg("m")).ss(arg("i"))})
        elif url.path == "/api/family":
            family = query.get("family", ["kinase"])[0]
            self._json(self.viewer.session(arg("m")).family(family, arg("i")))
        elif url.path == "/api/ligands":
            # every ligand of every model asked for, in one answer: the 2D panel steps
            # through all of them, and a series is a model per design
            out = []
            for text in query.get("ms", [""])[0].split(","):
                if not text:
                    continue
                m = int(text)
                if not 0 <= m < len(self.viewer.models) or self.viewer.models[m].closed:
                    continue
                try:
                    found = self.viewer.session(m).ligand_molecules()
                except Exception:  # one model without a readable ligand is not fatal
                    continue
                name = self.viewer.models[m].name
                for k, x in enumerate(found):
                    out.append({"m": m, "k": k, "label": x["label"], "size": x["size"],
                                "model": name})  # fmt: skip
            self._json({"ligands": out})
        elif url.path == "/api/ligand2d":
            sel = [int(x) for x in query.get("sel", [""])[0].split(",") if x]
            dark = query.get("dark", ["1"])[0] == "1"
            # how the drawing is laid out and what it shows; none of it touches the
            # structure, so it stays a GET like the drawing it asks for
            branches = json.loads(query.get("branches", ["[]"])[0] or "[]")
            self._json(self.viewer.session(arg("m")).ligand2d(
                sel, dark=dark, which=int(query.get("which", ["0"])[0]),
                hydrogens=query.get("h", ["none"])[0],
                stereo=query.get("stereo", ["0"])[0] == "1",
                rotate=float(query.get("rotate", ["0"])[0]),
                flip=query.get("flip", [""])[0],
                branches=branches,
                layout=int(query.get("layout", ["0"])[0])))  # fmt: skip
        elif url.path == "/api/ligprops":
            sel = [int(x) for x in query.get("sel", [""])[0].split(",") if x]
            try:
                self._json(self.viewer.session(arg("m")).ligand_properties(
                    sel, which=int(query.get("which", ["0"])[0])))  # fmt: skip
            except Exception as exc:  # no ligand yet: the readout hides, not the page
                self._json({"error": str(exc)})
        elif url.path == "/api/atom":
            self._json(self.viewer.session(arg("m")).atom_info(arg("a")))
        elif url.path == "/api/stereocentre":
            try:
                self._json(self.viewer.session(arg("m")).stereocentre(arg("a")))
            except ValueError as e:  # not a centre at all: the menu leaves it out
                self._json({"error": str(e)})
        elif url.path == "/api/smiles":
            sel = [int(x) for x in query.get("sel", [""])[0].split(",") if x]
            exact = query.get("exact", ["0"])[0] == "1"
            self._json({"molecules": self.viewer.session(arg("m")).smiles(sel, exact)})
        elif url.path == "/api/contacts":
            self._json({"contacts": self.viewer.contacts(arg("m"), arg("i"))})
        else:
            self._static(url.path)

    def _post(self) -> None:
        url = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        if not secrets.compare_digest(self.headers.get("X-Boonza-Token", ""), self.token):
            self._json({"error": "this request did not come from the viewer's page"}, 403)
            return
        if url.path == "/api/upload":  # a file's bytes, its name in a header
            from urllib.parse import unquote

            name = unquote(self.headers.get("X-Filename", ""))
            self._json({"added": self.viewer.upload(name, raw), **self.viewer.listing()})
            return
        body = json.loads(raw or b"{}")
        if url.path == "/api/python":
            if self.console is None:
                self._json({"error": "the Python line is offered only when boonza view listens "
                                     "on this machine alone (127.0.0.1)"}, 403)  # fmt: skip
                return
            # the script given when boonza view started is run from here: the page asks
            # for it, and its text never comes from the page
            code = self.script[1] if body.get("script") and self.script else body.get("code", "")
            self._json(self.console.run(str(code), int(body.get("m", 0)),
                                        body.get("sel", [])))  # fmt: skip
            return
        if url.path == "/api/open":
            self._json({"added": self.viewer.open(body["path"]), **self.viewer.listing()})
            return
        if url.path == "/api/map_close":
            maps = self.viewer.maps
            if not 0 <= int(body["i"]) < len(maps):
                raise IndexError(f"map {body['i']} of {len(maps)}")
            maps[int(body["i"])].close()
            self._json({"closed": int(body["i"])})
            return
        if url.path == "/api/build":
            centre = body.get("centre") or (0, 0, 0)
            if body.get("sequence") is not None:
                added = self.viewer.build_peptide(str(body["sequence"]),
                                                  str(body.get("conformation") or "helix"),
                                                  centre)  # fmt: skip
            else:
                added = self.viewer.build(str(body["smiles"]), centre)
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/fetch":
            self._json({"added": self.viewer.fetch(body["id"]), **self.viewer.listing()})
            return
        if url.path == "/api/membrane_plan":
            # what a build of the same would come to: asked at every change, so no job
            keys = ("shape", "model", "upper", "lower", "protein", "frame", "copies", "distance",
                    "size", "radius", "length", "area_per_lipid", "between", "separation",
                    "numbers")  # fmt: skip
            given = {k: body[k] for k in keys if body.get(k) is not None}
            self._json({"plan": self.viewer.plan_membrane(**given)})
            return
        if url.path == "/api/membrane":
            keys = ("shape", "model", "upper", "lower", "protein", "frame", "copies", "distance",
                    "size", "radius", "length", "area_per_lipid", "water", "salt", "elastic",
                    "folder", "seed", "between", "separation", "numbers", "elastic_kJ",
                    "elastic_nm", "elastic_lower_nm")  # fmt: skip
            given = {k: body[k] for k in keys if body.get(k) is not None}

            def build(progress):
                added, report = self.viewer.build_membrane(**given)
                return {"added": added, "report": report, **self.viewer.listing()}

            self._job(build)
            return
        if url.path == "/api/membrane_run":
            self._job(lambda progress: self.viewer.run_membrane(
                int(body["m"]), nanoseconds=float(body.get("nanoseconds", 1.0)),
                temperature=float(body.get("temperature", 310.0)),
                pressure=bool(body.get("pressure", True)), path=bool(body.get("path", True)),
                progress=progress,
            ))  # fmt: skip
            return
        if url.path == "/api/align":
            mobile = self.viewer.session(int(body["m"]))
            ref = self.viewer.session(int(body["ref"]))
            how = {k: body.get(k) for k in ("sel", "ref_sel", "chain", "ref_chain", "ref_frame")}
            self._json(mobile.align(ref, body.get("method", "matchmaker"), **how))
            return
        if url.path == "/api/save_session":
            self._json({"path": self.viewer.save_session(body["path"], body.get("page") or {})})
            return
        if url.path == "/api/copy_into":
            self._json(self.viewer.copy_into(int(body["m"]), int(body["into"]),
                                             body.get("atoms") or None,
                                             int(body.get("frame", 0))))  # fmt: skip
            return
        if url.path == "/api/clone":
            added = self.viewer.clone(int(body["m"]), body.get("atoms") or None,
                                      int(body.get("frame", 0)))  # fmt: skip
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/split":
            added = self.viewer.split(int(body["m"]), str(body.get("by", "chain")),
                                      int(body.get("frame", 0)))  # fmt: skip
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/series":
            added = self.viewer.create_series(int(body["m"]), body.get("atoms") or [],
                                              int(body.get("frame", 0)))  # fmt: skip
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/series_add":
            added = self.viewer.add_to_series(int(body["m"]))
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/series_join":
            added = self.viewer.join_series(int(body["m"]), str(body["group"]),
                                            body.get("atoms") or None,
                                            int(body.get("frame", 0)),
                                            bool(body.get("move", False)))  # fmt: skip
            self._json({"added": added, **self.viewer.listing()})
            return
        if url.path == "/api/series_merge":
            moved = self.viewer.merge_series(str(body["group"]), str(body["into"]))
            self._json({"moved": moved, **self.viewer.listing()})
            return
        if url.path == "/api/series_split":
            moved = self.viewer.split_series(body.get("members") or [])
            self._json({"moved": moved, **self.viewer.listing()})
            return
        if url.path == "/api/series_note":
            self.viewer.set_note(int(body["m"]), str(body.get("note", "")))
            self._json(self.viewer.listing())
            return
        if url.path == "/api/series_receptor":
            r = body.get("receptor")
            self.viewer.set_receptor(str(body["group"]), None if r is None else int(r))
            self._json(self.viewer.listing())
            return
        if url.path == "/api/series_properties":
            self._json({"properties": self.viewer.series_properties(str(body["group"]))})
            return
        if url.path == "/api/series_save":
            self._json({"path": self.viewer.save_series(str(body["group"]), body["path"])})
            return
        if url.path == "/api/series_download":
            group = str(body["group"])
            name = group.replace(" ", "_") + ".sdf"
            saved = {"Content-Disposition": f'attachment; filename="{name}"'}
            data = self.viewer.series_sdf(group).encode()
            self._send(data, "application/octet-stream", headers=saved)
            return
        if url.path == "/api/series_report":
            group = str(body["group"])
            name = group.replace(" ", "_") + ".html"
            saved = {"Content-Disposition": f'attachment; filename="{name}"'}
            page = self.viewer.series_report(group, float(body.get("ph", 7.4)))
            self._send(page.encode(), "text/html; charset=utf-8", headers=saved)
            return
        if url.path == "/api/series_report_save":
            path = self.viewer.save_series_report(str(body["group"]), body["path"],
                                                  float(body.get("ph", 7.4)))  # fmt: skip
            self._json({"path": path})
            return
        if url.path == "/api/close":
            self.viewer.close(int(body["m"]))
            self._json(self.viewer.listing())
            return
        if "ligandff" in body:  # the page's choice, with every request that needs one
            self.viewer.set_ligandff(body["ligandff"], body.get("charge_model") or "auto")
        session = self.viewer.session(int(body.get("m", 0)))
        if url.path == "/api/select":
            ids = session.select(str(body.get("sel", "")), int(body.get("frame", 0)))
            self._json({"ids": ids.tolist()})
        elif url.path == "/api/download":
            data, name = session.export(str(body.get("fmt", "pdb")), body.get("atoms") or (),
                                        int(body.get("frame", 0)))  # fmt: skip
            saved = {"Content-Disposition": f'attachment; filename="{name}"'}
            self._send(data, "application/octet-stream", headers=saved)
        elif url.path == "/api/hbonds":
            a = body["a"] if isinstance(body["a"], list) else str(body["a"])
            self._json(session.hbonds(a, body.get("b") or None,
                                      int(body.get("frame", 0))))  # fmt: skip
        elif url.path == "/api/glue":
            session.set_glue(
                bool(body.get("whole", True)), body.get("center"), body.get("fit"), body.get("glue")
            )
            self._json({"ok": True})
        elif url.path == "/api/edit":
            self._json(session.edit(body["op"], body.get("atoms", ()), body.get("value"),
                                    hydrogens=bool(body.get("hydrogens", True))))  # fmt: skip
        elif url.path == "/api/undo":
            self._json(session.undo())
        elif url.path == "/api/redo":
            self._json(session.redo())
        elif url.path == "/api/surface_charges":
            self._json(session.surface_charges())
        elif url.path == "/api/assign_ff":
            s = session
            s._parameterized()
            self._json({"ok": True, "atom": s.atom_info(int(body["a"])) if "a" in body else None})
        elif url.path == "/api/set_chirality":
            self._json(session.set_chirality(int(body["atom"]), str(body["want"])))
        elif url.path == "/api/set_ligand":
            self._json(session.set_ligand(body["atoms"]))
        elif url.path == "/api/set_positions":
            self._json(session.set_positions(body["atoms"], body["xyz"]))
        elif url.path == "/api/set_distance":
            self._json(session.set_distance(body["atoms"], float(body["value"])))
        elif url.path == "/api/helix_axis":
            self._json(session.helix_axis(body.get("atoms", ())))
        elif url.path == "/api/turn_helix":
            self._json(session.turn_helix(body.get("atoms", ()), float(body.get("degrees", 0)),
                                          float(body.get("slide", 0))))  # fmt: skip
        elif url.path == "/api/set_angle":
            self._json(session.set_angle(body["atoms"], float(body["value"])))
        elif url.path == "/api/save":
            self._json(session.save(body["path"]))
        elif url.path == "/api/dihedral":
            self._json(session.dihedral(body["atoms"], body.get("side", "smaller")))
        elif url.path == "/api/set_dihedral":
            self._json(session.set_dihedral(body["atoms"], float(body["angle"]),
                                            body.get("side", "smaller")))  # fmt: skip
        elif url.path == "/api/dihedral_scan":
            self._json(session.dihedral_scan(body["atoms"], float(body.get("step", 10)),
                                             body.get("side", "smaller")))  # fmt: skip
        elif url.path == "/api/minimize":
            self._json(
                self.viewer.minimize(
                    int(body.get("m", 0)),
                    body.get("mode"),
                    path=bool(body.get("path")),
                    rem=bool(body.get("rem")),
                    mobile=body.get("mobile") or None,
                    restraint=float(body.get("restraint", 10.0)),
                    fixed=body.get("fixed"),
                    tethered=body.get("tethered"),
                    solvent=body.get("solvent", "rf"),
                    pocket=float(body.get("pocket", 5.0)),
                    rest=body.get("rest", "frozen"),
                )
            )
        elif url.path == "/api/dynamics":
            self._json(
                self.viewer.dynamics(
                    int(body.get("m", 0)),
                    body.get("mode"),
                    path=bool(body.get("path")),
                    mobile=body.get("mobile") or None,
                    restraint=float(body.get("restraint", 10.0)),
                    fixed=body.get("fixed"),
                    tethered=body.get("tethered"),
                    solvent=body.get("solvent", "rf"),
                    pocket=float(body.get("pocket", 5.0)),
                    rest=body.get("rest", "frozen"),
                    picoseconds=float(body.get("picoseconds", 10.0)),
                    temperature=float(body.get("temperature", 300.0)),
                    minimize_first=bool(body.get("minimize_first", True)),
                )
            )
        elif url.path == "/api/sites":
            text = ("ligand", "align", "glue", "receptor", "radius", "rank", "shell")
            number = ("enrichment", "spacing", "buried", "min_volume", "interval_ns",
                      "temperature", "hysteresis")  # fmt: skip
            settings = {k: str(body[k]) for k in text if body.get(k)}
            settings |= {k: float(body[k]) for k in number if body.get(k) not in (None, "")}
            settings |= {k: int(body[k]) for k in ("first", "last", "stride")
                         if body.get(k) not in (None, "")}  # fmt: skip
            if "periodic" in body:
                settings["periodic"] = bool(body["periodic"])
            self._json(self.viewer.binding_sites(int(body.get("m", 0)), **settings))
        elif url.path == "/api/gbsa":
            self._json(
                self.viewer.gbsa(
                    int(body.get("m", 0)),
                    model=body.get("model", "GBn2"),
                    salt=float(body.get("salt", 0.0)),
                    frame=int(body.get("frame", 0)),
                    all_frames=bool(body.get("all")),
                    stride=int(body.get("stride", 1)),
                )
            )
        else:
            self._json({"error": "not found"}, 404)

    def _static(self, path: str) -> None:
        if path == "/favicon.ico":  # none: say so without an error in the page's console
            self._send(b"", "image/x-icon", 204)
            return
        name = "index.html" if path in ("", "/") else path.lstrip("/")
        f = STATIC / name
        # only files directly in the viewer directory
        if "/" in name or f.suffix not in TYPES or not f.is_file():
            self._json({"error": "not found"}, 404)
            return
        body = f.read_bytes()
        if name == "index.html":  # the token, for the page's own requests
            meta = f'<meta name="boonza-token" content="{self.token}">'
            meta += f'<meta name="boonza-python" content="{int(self.console is not None)}">'
            if self.script and self.console is not None:
                meta += f'<meta name="boonza-script" content="{html.escape(self.script[0])}">'
            body = body.replace(b"</head>", meta.encode() + b"</head>", 1)
        self._send(body, TYPES[f.suffix] + "; charset=utf-8")


def _viewer(what) -> Viewer:
    if isinstance(what, Viewer):
        return what
    if isinstance(what, Session):
        return Viewer([Model(what.title or "model", lambda: what)], title=what.title)
    return Viewer([Model("model", lambda: Session(what))])


def _finite(obj):
    """``obj`` with every float that is not finite replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def _dumps(obj) -> str:
    """JSON a browser will parse.

    ``json.dumps`` writes NaN and Infinity as bare tokens, which ``JSON.parse``
    rejects -- and it rejects the whole body, so one such number anywhere in a
    response means nothing in it loads.  They go out as ``null`` instead, which
    is what a number that is not a number is.  The first attempt costs nothing
    when there is none, and only a response that has one is walked.
    """
    try:
        return json.dumps(obj, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(obj), separators=(",", ":"), allow_nan=False)


LOCAL = ("127.0.0.1", "localhost", "::1")


def make_server(what, host: str = "127.0.0.1", port: int = 8765,
                python: bool | None = None, script=None) -> ThreadingHTTPServer:  # fmt: skip
    """An HTTP server (not started) for a Viewer, a Session or a System; ``port=0``
    picks a free port.  ``python``: offer the Python line (default: when ``host`` is
    this machine alone).  ``script``: a file of such lines (or a (name, code) pair) the
    page runs each time it has loaded its models."""
    from .console import Console

    viewer = _viewer(what)
    python = host in LOCAL if python is None else python
    if script is not None:
        if not python:
            raise ValueError("a script is Python run as you, so it goes with a view that "
                             "listens on this machine alone (--host 127.0.0.1)")  # fmt: skip
        if not isinstance(script, tuple):
            script = (os.path.basename(script), Path(script).read_text())
    handler = type("Handler", (_Handler,), {
        "viewer": viewer, "token": secrets.token_urlsafe(24),
        "console": Console(viewer) if python else None, "script": script})  # fmt: skip
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


#: where ``serve`` looks for a port when none is given: 8765, then the next ones
PORTS = range(8765, 8785)


def _free_server(viewer, host: str, port: int | None, script=None) -> ThreadingHTTPServer:
    """A server on ``port``; with none, on the first of PORTS not in use (another
    viewer, a tunnel), else any free one."""
    if port is not None:
        try:
            return make_server(viewer, host, port, script=script)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            why = (f"port {port} is in use (another boonza view, or a tunnel?): give "
                   "another --port, or leave it out to take a free one")  # fmt: skip
            raise OSError(e.errno, why) from None
    for p in [*PORTS, 0]:
        try:
            return make_server(viewer, host, p, script=script)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
    raise AssertionError("port 0 is always free")


def serve(what, trajectory=None, atoms=None, host: str = "127.0.0.1",
          port: int | None = None, open_browser: bool = True, script=None,
          **glue) -> None:  # fmt: skip
    """View a System (and ``trajectory``), a Session or a Viewer in the browser until
    interrupted.  ``port``: default the first free one from 8765 on.  ``script``: a
    file of Python console lines the page runs once its models are up.  ``glue``:
    ``whole``, ``center`` and ``fit`` as for :class:`Session`."""
    if not isinstance(what, (Viewer, Session)):
        what = Session(what, trajectory, atoms, **glue)
    viewer = _viewer(what)
    server = _free_server(viewer, host, port, script)
    port = server.server_address[1]
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    what = (f"{len(viewer)} models" if len(viewer) > 1 else
            viewer.title or ("1 model" if len(viewer) else "an empty view"))  # fmt: skip
    print(f"boonza view: {what} at {url}")
    print(f"  (on a remote machine: ssh -L {port}:localhost:{port} <host>, then open {url}; "
          "Ctrl-C stops)")  # fmt: skip
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
