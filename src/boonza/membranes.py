"""A membrane in any model: one call, with the model named.

``model`` is one of Martini's lipid sets -- ``martini3``, ``martini3.lipidome`` or
``martini2`` (:data:`MARTINI`, the files of :data:`boonza.martini.LIPID_SETS`) -- or a
GrimeMadsen parameter set, ``wen2025``, ``kim2022`` or ``kim2027``
(:data:`boonza.grimemadsen.MODELS`), or a :class:`boonza.grimemadsen.Model` of one's own
(:func:`boonza.grimemadsen.forcefield`).  What every model is asked is named here and
means the same in each; what only one model has goes to it as it is.  A Martini membrane
comes back as a :class:`boonza.martini.Martinized`, in water with its ions; a
GrimeMadsen one as a :class:`boonza.System`, the model having no water.

Where the lipids go is :mod:`boonza.placement`'s, the same for every model.
"""

from __future__ import annotations

import functools

from .placement import SHAPES

#: Martini's lipid sets, and the Martini each one is.
MARTINI = {"martini3": 3, "martini3.lipidome": 3, "martini2": 2}

_SETTINGS = """
    The size is in Å and a lipid is named as its model names it (``POPC``, ``TO``;
    ``PL``, ``TG``).  ``area_per_lipid`` (Å²; Martini's 60, GrimeMadsen's 64 by default)
    and ``seed`` are every model's.

    Martini's own: ``water`` (Å beyond the lipids and the protein), ``salt`` (mol/L),
    ``protein`` (a martinized system, from :func:`boonza.martinize`, its z the membrane
    normal), ``protein_origin``, ``protein_shift``, ``copies``, ``protein_distance``,
    ``lipid_clash``, ``overlap`` (a flat membrane's: ``"shift"`` moves a lipid the
    protein touches aside, ``"remove"`` leaves it out), ``bound`` (lipids already in
    the protein's sites) and ``lipid_itps`` (lipid files in place of the set's, a set's
    name standing for its files).

    GrimeMadsen's own: ``temperature`` (K, the one the parameters, in kT, are turned into
    kcal/mol at and so the one to run at), ``angle`` (a phospholipid's angle strength,
    kT/rad², for all or by name), ``protein`` (a :class:`boonza.grimemadsen.Protein`),
    ``clearance`` (Å around it that no lipid keeps a bead in), ``height`` (a flat box's z)
    and ``padding`` (Å of nothing around a vesicle or a tube).
"""


def _builders(model, settings: dict) -> dict:
    """The model's bilayer, vesicle and tube, each taking this module's arguments;
    ``lipid_itps`` is taken out of ``settings`` for a Martini model."""
    from . import grimemadsen as gm

    if isinstance(model, gm.Model) or (isinstance(model, str) and model in gm.MODELS):
        each = {"bilayer": gm._bilayer, "vesicle": gm._vesicle, "tube": gm._tube}
        return {k: functools.partial(f, model=model) for k, f in each.items()}
    if isinstance(model, str) and model in MARTINI:
        from . import martini as mt
        from .martini import membrane as built

        files = mt.lipid_files(model, settings.pop("lipid_itps", None))
        each = {"bilayer": built._bilayer, "vesicle": built._vesicle, "tube": built._tube}
        return {k: functools.partial(f, files, martini=MARTINI[model]) for k, f in each.items()}
    raise ValueError(f"a membrane is built in {', '.join(MARTINI)} or a GrimeMadsen set "
                     f"({', '.join(gm.MODELS)}, or a grimemadsen.Model), "
                     f"not {model!r}")  # fmt: skip


def bilayer(upper: dict, lower: dict | None = None, *, model, size=None, numbers: bool = False,
            between: dict | None = None, separation: float = 0.0, **settings):  # fmt: skip
    """A flat bilayer in the xy plane, its midplane at the middle of the box.

    ``upper``/``lower``: lipid name -> share in each leaflet (``lower`` is ``upper`` by
    default), on the lattice nearest ``area_per_lipid`` Å² a lipid.  The membrane is
    ``size`` Å square, or (x, y); 100 Å square by default.  With ``numbers`` they are how
    many of each lipid a leaflet has instead, ``size`` is left out, and the box is the
    square the larger leaflet covers (and the protein beside it): x and y are the same.

    ``between`` makes it a trilayer, the model of a lipid droplet's surface: the two
    leaflets ``separation`` Å apart, and the space between them filled with the molecules
    named, by share, as many as that volume holds -- ``between={"TO": 1},
    separation=60.0`` for 6 nm of triolein under two monolayers.
    """
    build = _builders(model, settings)["bilayer"]
    return build(upper, lower, size=size, numbers=numbers, between=between,
                 separation=separation, **settings)  # fmt: skip


def vesicle(outer: dict, inner: dict | None = None, *, model, radius: float, **settings):
    """A vesicle, a bilayer closed on itself, at the centre of a cubic box.

    ``radius`` (Å) is its midsurface's, where the two leaflets meet, and ``outer``/
    ``inner`` the leaflets' lipids by share (``inner`` is ``outer`` by default).  Each
    leaflet has as many lipids as ``area_per_lipid`` allows on the sphere through its
    own middle, so the outer one holds more; ``spacing`` (Å) is how far apart those two
    middles are (the model's lipids' length by default), more of it giving the outer
    leaflet more lipids and the inner fewer.  Neither lipids nor water cross the
    membrane in a run of ordinary length, so what each leaflet and the inside have is
    what was built.
    """
    build = _builders(model, settings)["vesicle"]
    return build(outer, inner, radius=float(radius), **settings)


def tube(outer: dict, inner: dict | None = None, *, model, radius: float, length: float,
         **settings):  # fmt: skip
    """A membrane tube, a bilayer rolled into a cylinder along z and joined to itself
    across the box, so that it is endless.

    ``radius`` (Å) is its midsurface's and ``length`` the box's z.  ``outer``/``inner``,
    ``area_per_lipid`` and ``spacing`` are as a :func:`vesicle` takes them.
    """
    build = _builders(model, settings)["tube"]
    return build(outer, inner, radius=float(radius), length=float(length), **settings)


def membrane(shape: str, upper: dict, lower: dict | None = None, *, model, size=None,
             numbers: bool = False, between: dict | None = None, separation: float = 60.0,
             radius: float | None = None, length: float | None = None, **settings):  # fmt: skip
    """A membrane of ``shape`` (:data:`boonza.placement.SHAPES`: ``bilayer``,
    ``trilayer``, ``vesicle`` or ``tube``), by name: what ``boonza md`` and the viewer's
    Membrane Builder build with, so that one cannot be asked for what the other cannot.

    ``upper``/``lower`` are the outer and inner leaflets of a curved one.  What each
    shape takes is checked here: ``size`` and ``numbers`` are a flat membrane's
    (:func:`bilayer`), ``between``/``separation`` a trilayer's, ``radius`` a vesicle's
    (:func:`vesicle`) and a tube's and ``length`` a tube's (:func:`tube`), and so is
    ``spacing``; the rest goes to the builder as it is.
    """
    if shape not in SHAPES:
        raise ValueError(f"a membrane is one of {', '.join(SHAPES)}, not {shape!r}")
    flat = shape in ("bilayer", "trilayer")
    if numbers and not flat:
        raise ValueError(f"a {shape} is the size of its radius: its lipids are given as shares, "
                         "not numbers")  # fmt: skip
    if between and shape != "trilayer":
        raise ValueError("lipids between the leaflets make a trilayer: shape = 'trilayer'")
    if shape == "trilayer" and not between:
        raise ValueError("a trilayer has neutral lipids between its leaflets: "
                         "give them, e.g. TO (triolein)")  # fmt: skip
    if settings.get("spacing") is not None and flat:
        raise ValueError("'spacing' shares a vesicle's or a tube's lipids between its "
                         "leaflets: a flat membrane's are as many as its area holds")  # fmt: skip
    if settings.get("bound") and not flat:
        raise ValueError(f"lipids bound to the protein are built into a flat membrane, not a "
                         f"{shape}")  # fmt: skip
    lower = lower or None
    if flat:
        trilayer = shape == "trilayer"
        return bilayer(upper, lower, model=model, size=None if numbers else size, numbers=numbers,
                       between=between if trilayer else None,
                       separation=float(separation) if trilayer else 0.0, **settings)  # fmt: skip
    if radius is None:
        raise ValueError(f"a {shape} is built to a radius: give it, in Å")
    if shape == "vesicle":
        return vesicle(upper, lower, model=model, radius=radius, **settings)
    if length is None:
        raise ValueError("a tube is built to a length along z: give it, in Å")
    return tube(upper, lower, model=model, radius=radius, length=length, **settings)


for _f in (bilayer, vesicle, tube, membrane):
    _f.__doc__ += _SETTINGS
del _f
