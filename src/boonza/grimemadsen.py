"""The GrimeMadsen lipid model: solvent-free phospholipids and triglyceride, four beads each.

A phenomenological model (Grime & Madsen 2019, arXiv:1910.05362): a lipid is a
straight chain of four beads 7.5 Å apart, and beads meet through one soft pair
(``soft_cosine``: a force a cos(pi r / 2 r0) pushing up to r0, then
-b sin(pi (r - r0) / (rc - r0)) pulling to rc).  There is no water and no charge;
what holds a bilayer together is the pull between interface beads and between tail
beads, and what bends it is the lipid's two angles.  Everything is set in kT, so the
model is the same at any temperature and the numbers below are turned into
kcal/mol at the one a system is built for.

Two sets of parameters are here, and a system is built from one of them:

``wen2025``
    The set optimized for large membranes (Wen, Luo & Madsen, Biophys. Rep. 2025,
    doi:10.1016/j.bpr.2025.100238): head and tail beads of 7.5 Å, an interface bead
    of 6.3 Å whose pull reaches 10% further (16.5 Å), a = 50 kT/Å (30 between
    heads).  ``PL`` is its phospholipid.  ``TG`` beside it is boonza's own
    combination: the triglyceride of ``kim2022`` with itself (a = 25 kT/Å) but
    with one pull, b, for all its pairs, and a = 35 kT/Å where it meets the
    phospholipid.  ``DG``, a diacylglycerol, is boonza's own too: a glycerol bead
    and two of ``PL``'s tail beads, without angles.  The glycerol is a tail bead to
    its own kind, and a tail pulls it 0.8 times as hard as another tail and pushes
    it at 35 kT/Å, so that the liquid is an oil with its glycerols turned to the
    surface (1.13 nm³ a molecule and 17.7 mN/m, where diolein has 1.12 and 17.2).
    ``PL``'s interface bead pulls it as it pulls another of itself but over 15 Å
    and not 16.5, so that in a membrane it stays under the interface: nearly all
    of it is in the leaflets up to 20%, the leaflets hold about 25 mol% at most,
    what is over that is a lens between them at 40%, and it crosses from one
    leaflet to the other freely.

``kim2022``
    The set of Kim, Li, Farese, Walther & Voth (J. Phys. Chem. B 2022,
    doi:10.1021/acs.jpcb.1c09683) and of the seipin work that followed (eLife 2022,
    doi:10.7554/eLife.75808): a = 25 kT/Å, a head of 4.5 Å.  ``PLS`` is its soft
    phospholipid (an angle of 0.5 kT) and ``PLT`` its stiff one (2.0 kT), which mix
    freely; ``TG`` is its triglyceride, which has no angles.

In both, b is 7/3/7.5 kT/Å (1.1 times that between the triglyceride glycerols of
``kim2022``), the
pairs that pull are interface-interface, tail-tail, glycerol-glycerol and
glycerol-tail, and every other pair only pushes.  The paper's table gives the pull
as 1.0 and 1.1 kT/Å; the potentials its simulations ran with have 7/3/7.5 times
that, which is what is here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .membrane import Lipid, lay, sphere_points
from .system import System

KB = 1.987204259e-3  # kcal/mol/K
LENGTH = 7.5  # Å: a bead, and a bond
B = 7.0 / 3 / LENGTH  # kT/Å, b of the pairs that attract (the model's "1.0")
#: Å between the middles of a bilayer's two leaflets, where a closed membrane's
#: lipids are counted
SEPARATION = 30.0
TEMPERATURE = 310.0  # K
TIMESTEP = 0.050  # ps
FRICTION = 0.01  # 1/ps: a Langevin thermostat with a time of 100 ps
AREA_PER_LIPID = 64.0  # Å², what a leaflet is laid at before it finds its own
#: The system properties :func:`build` records: the temperature its kT were turned into
#: kcal/mol at (K), and the parameter set.
TEMPERATURE_KEY = "grimemadsen_temperature"
MODEL_KEY = "grimemadsen_model"


def _one(x) -> bool:
    """A single number, not one for each."""
    return isinstance(x, (int, float, np.integer, np.floating))


@dataclass(frozen=True)
class Molecule:
    """A molecule of the model: its beads from the head down, and its angles' strength."""

    beads: tuple  # each bead's type
    names: tuple
    # kT/rad², of fc (theta - 180°)²; None: no angles.  One for all, or one for each
    # three beads in a row, each a strength or (theta0 in degrees, strength)
    angle: float | tuple | None
    separation: int = 1  # bonds between two of its beads that do not meet
    mass: float | tuple | None = None  # of a bead, g/mol, or of each; None: the set's
    # each bond's (r0 Å, fc kT/Å²) down the chain, None for the set's; None: all the set's
    bonds: tuple | None = None

    def masses(self, default: float) -> list:
        if self.mass is None or _one(self.mass):
            return [float(self.mass or default)] * len(self.beads)
        return [float(x) for x in self.mass]

    def bond_terms(self, default: float) -> list:
        """(r0 Å, fc kT/Å²) of each bond down the chain."""
        given = self.bonds or [None] * (len(self.beads) - 1)
        return [(LENGTH, default) if b is None else (float(b[0]), float(b[1])) for b in given]

    def angle_terms(self, strength=None) -> list:
        """(theta0 degrees, fc kT/rad²) of each three beads in a row; ``strength``
        replaces every fc.  Empty for a molecule without angles."""
        n = len(self.beads) - 2
        if self.angle is None or n < 1:
            return []
        each = [self.angle] * n if _one(self.angle) else list(self.angle)
        each = [(180.0, float(a)) if _one(a) else (float(a[0]), float(a[1])) for a in each]
        return [(th, fc if strength is None else float(strength)) for th, fc in each]


@dataclass
class Model:
    """A set of parameters: the pairs of its bead types, in kT and Å, and its molecules.

    The two that come with boonza are in ``MODELS``; :func:`forcefield` gives a copy of
    one to change (``pair``, ``add_lipid``) and hand to the builders as ``model``."""

    A: float  # a of every pair that is not named, kT/Å
    pairs: dict  # (type, type) -> a, b, r0, rc
    molecules: dict
    mass: float  # of a bead, g/mol
    bond: float = 25.0  # kT/Å², of fc (r - LENGTH)²
    name: str = "custom"
    kinds: tuple = ()  # the types of its proteins' beads, beside its molecules'

    def copy(self, name: str | None = None) -> Model:
        return Model(self.A, dict(self.pairs), dict(self.molecules), self.mass, self.bond,
                     name or self.name, tuple(self.kinds))  # fmt: skip

    def add_protein(self, protein: Protein) -> None:
        """Make room for a protein: its beads' types, how each meets a lipid's
        (``protein.meets``; a pair it does not name only pushes, at the set's ``A``), and
        the push between two protein beads, its own or another protein's."""
        new = [k for k in dict.fromkeys(protein.kinds) if k not in self.kinds]
        clash = sorted(set(new) & set(self.types))
        if clash:
            raise ValueError(f"{protein.name}: {', '.join(clash)} are lipid bead types here")
        self.kinds = (*self.kinds, *new)
        for i, k1 in enumerate(self.kinds):
            for k2 in self.kinds[i:]:
                if k1 in new or k2 in new:
                    self.pairs[(k1, k2)] = soft(protein.push, protein.reach)
        for (kind, lipid), pair in protein.meets.items():
            self.pairs[(kind, lipid)] = tuple(float(x) for x in pair)

    def add_lipid(self, name: str, types, names=None, angle=None, exclude: int = 3,
                  mass=None, bonds=None) -> Molecule:  # fmt: skip
        """Add (or replace) a molecule: a chain of beads of ``types``, head first.

        ``names``: its beads' names (default: the types, numbered where one repeats).
        ``angle``: kT/rad², one strength for every three beads in a row (straight at
        180°), or one for each, a strength or (theta0 in degrees, strength); None for
        no angles.  ``exclude``: two of its beads this many bonds apart or fewer do not
        meet (3: none of a four-bead lipid's do; 1: only bonded ones do not).  ``mass``:
        g/mol, one or one for each bead (default: the set's).  ``bonds``: (r0 Å, fc
        kT/Å²) of each bond down the chain, None for the set's 7.5 Å and its strength.
        A type the set has no pair for only pushes every other, at the set's ``A``.
        """
        types = tuple(types)
        if len(types) < 1:
            raise ValueError("a lipid is one bead at least")
        if names is None:
            names = [t if types.count(t) == 1 else f"{t}{types[:k + 1].count(t)}"
                     for k, t in enumerate(types)]  # fmt: skip
        names = tuple(names)
        if len(names) != len(types) or len(set(names)) != len(names):
            raise ValueError("a lipid's beads each have a name of their own")
        n = len(types)
        for what, given, want in (("mass", mass, n), ("angle", angle, n - 2),
                                  ("bonds", bonds, n - 1)):  # fmt: skip
            if given is not None and not _one(given) and len(given) != want:
                raise ValueError(f"{name}: {what} is one value or {want}, for {n} beads")

        def fixed(x):  # a list, or a list of pairs, as tuples
            if x is None or _one(x):
                return x
            return tuple(v if v is None or _one(v) else tuple(v) for v in x)

        mol = Molecule(types, names, fixed(angle), int(exclude), fixed(mass), fixed(bonds))
        self.molecules[name] = mol
        return mol

    @property
    def types(self) -> tuple:
        seen = []
        for mol in self.molecules.values():
            seen += [t for t in mol.beads if t not in seen]
        return (*seen, *self.kinds)

    def pair(self, t1: str, t2: str, a: float | None = None, b: float | None = None,
             r0: float | None = None, rc: float | None = None) -> tuple:  # fmt: skip
        """a, b, r0, rc of two types, in kT/Å and Å: the named pair, or a push alone.
        Any of the four given is set first, the others staying as they were."""
        key = (t2, t1) if (t2, t1) in self.pairs else (t1, t2)
        now = self.pairs.get(key) or (self.A, 0.0, LENGTH, 2 * LENGTH)
        if (a, b, r0, rc) != (None, None, None, None):
            now = tuple(float(new) if new is not None else old
                        for new, old in zip((a, b, r0, rc), now, strict=True))  # fmt: skip
            if not 0 < now[2] < now[3]:
                raise ValueError(f"{t1}-{t2}: r0 {now[2]:g} Å is to be under rc {now[3]:g} Å")
            self.pairs[key] = now
        return now


_PL = ("H", "I", "T", "T")
_PL_NAMES = ("H", "I", "T1", "T2")
_TG_NAMES = ("G", "T1", "T2", "T3")
_SOFT = (25.0, 0.0, LENGTH, 2 * LENGTH)  # a pair of kim2022 that only pushes
_SOFT_B = (25.0, B, LENGTH, 2 * LENGTH)  # and one that pulls
# A triglyceride bead and an optimized phospholipid's: a push of 35 kT/Å.  At 25 the
# triglyceride stays dissolved at 6%, and at 50 it gathers at 2% in a soft membrane.
_MEET = (35.0, 0.0, LENGTH, 2 * LENGTH)
_MEET_B = (35.0, B, LENGTH, 2 * LENGTH)

MODELS = {
    "wen2025": Model(
        A=50.0,
        pairs={
            ("H", "H"): (30.0, 0.0, LENGTH, 2 * LENGTH),
            ("I", "I"): (50.0, B, 0.84 * LENGTH, 1.1 * 2 * LENGTH),
            ("T", "T"): (50.0, B, LENGTH, 2 * LENGTH),
            # the triglyceride keeps kim2022's pairs with itself, but for one pull
            # for all of them (kim2022's glycerols pull 1.1 times as hard, which
            # changes nothing that was measured), so its tail is a type of its own
            # (TGT) beside the phospholipid's (T), which pushes twice as hard;
            # where the two meet the push is between theirs (_MEET)
            ("TGL", "TGL"): _SOFT_B,
            ("TGL", "TGT"): _SOFT_B,
            ("TGT", "TGT"): _SOFT_B,
            ("TGL", "T"): _MEET_B,
            ("TGT", "T"): _MEET_B,
            ("TGL", "I"): _MEET,
            ("TGT", "I"): _MEET,
            ("TGL", "H"): _MEET,
            ("TGT", "H"): _MEET,
            # the diacylglycerol's glycerol (DGI): a tail bead to its own kind, which
            # makes the liquid an oil, that the phospholipid's interface bead pulls,
            # which keeps it under the interface.  A tail pulls it 0.8 times as hard
            # as it pulls another tail and pushes it at 35 kT/Å: the weaker pull
            # brings the liquid's tension from 21 mN/m to diolein's 17 and turns the
            # glycerol to the surface, and the softer push takes back most of the
            # volume the weaker pull adds.  The interface's pull is the one between
            # two interface beads but for its reach, 15 Å and not 16.5: with 16.5 the
            # diacylglycerol never leaves the leaflets, even at 40%
            ("DGI", "DGI"): (50.0, B, LENGTH, 2 * LENGTH),
            ("DGI", "T"): (35.0, 0.8 * B, LENGTH, 2 * LENGTH),
            ("DGI", "I"): (50.0, B, 0.84 * LENGTH, 2 * LENGTH),
            ("DGI", "TGL"): _MEET_B,
            ("DGI", "TGT"): _MEET_B,
        },
        molecules={
            "PL": Molecule(_PL, _PL_NAMES, 1.0, separation=3),
            # diacylglycerol: a glycerol and two tails, as free to bend as the
            # triglyceride (no angle, and only its bonded beads do not meet)
            "DG": Molecule(("DGI", "T", "T"), ("G", "T1", "T2"), None),
            "TG": Molecule(("TGL", "TGT", "TGT", "TGT"), _TG_NAMES, None, mass=200.0),
        },  # fmt: skip
        mass=190.0,
        name="wen2025",
    ),
    "kim2022": Model(
        A=25.0,
        pairs={
            ("H", "H"): (25.0, 0.0, 0.6 * LENGTH, 2 * LENGTH),
            ("I", "I"): (25.0, B, LENGTH, 2 * LENGTH),
            ("T", "T"): (25.0, B, LENGTH, 2 * LENGTH),
            ("TGL", "TGL"): (25.0, 1.1 * B, LENGTH, 2 * LENGTH),
            ("TGL", "T"): (25.0, B, LENGTH, 2 * LENGTH),
            # the triglyceride's tail is the phospholipid's in everything but its name
            # (TGT, as in wen2025), so that a protein can meet the two differently
            ("TGL", "TGT"): _SOFT_B,
            ("TGT", "TGT"): _SOFT_B,
            ("TGT", "T"): _SOFT_B,
        },
        molecules={
            "PLS": Molecule(_PL, _PL_NAMES, 0.5),
            "PLT": Molecule(_PL, _PL_NAMES, 2.0),
            "TG": Molecule(("TGL", "TGT", "TGT", "TGT"), _TG_NAMES, None),
        },  # fmt: skip
        mass=200.0,
        name="kim2022",
    ),
}
#: The set a phospholipid belongs to; ``TG`` is in both and goes with the others.
MODEL_OF = {name: key for key, m in MODELS.items() for name in m.molecules if name != "TG"}
DEFAULT_MODEL = "wen2025"


def model_for(names, model: str | None = None) -> str:
    """The set the molecules ``names`` are built from: the one given, or the one their
    phospholipids belong to (``wen2025`` for triglyceride alone)."""
    sets = {MODEL_OF[n] for n in names if n in MODEL_OF}
    unknown = sorted(set(names) - set(MODEL_OF) - {"TG"})
    if unknown:
        raise ValueError(f"the GrimeMadsen lipid model has no {', '.join(unknown)}; it has "
                         f"{', '.join([*MODEL_OF, 'TG'])}")  # fmt: skip
    if model is not None:
        if model not in MODELS:
            raise ValueError(f"no parameter set {model!r}; there are {', '.join(MODELS)}")
        sets.add(model)
    if len(sets) > 1:
        raise ValueError("PL, DG are of the wen2025 set and PLS, PLT of kim2022: their beads "
                         "were not made to meet, so a system holds one set's lipids")  # fmt: skip
    return sets.pop() if sets else DEFAULT_MODEL


def forcefield(name: str = DEFAULT_MODEL) -> Model:
    """A copy of one of boonza's sets, to change and hand to the builders:

        ff = gm.forcefield("wen2025")
        ff.pair("TGL", "TGT", r0=7.5, rc=16.5)  # only what is named changes
        ff.add_lipid("LPL", ["H", "I", "T"], angle=1.0)
        s = gm.bilayer({"PL": 9, "LPL": 1}, model=ff)

    The sets in ``MODELS`` stay as they are."""
    if name not in MODELS:
        raise ValueError(f"no parameter set {name!r}; there are {', '.join(MODELS)}")
    return MODELS[name].copy(f"{name}, changed")


def _resolve(names, model) -> Model:
    """The set to build ``names`` from: a Model as given, or one of boonza's by name."""
    if isinstance(model, Model):
        unknown = sorted(set(names) - set(model.molecules))
        if unknown:
            raise ValueError(f"this force field has no {', '.join(unknown)}; it has "
                             f"{', '.join(model.molecules)}")  # fmt: skip
        return model
    return MODELS[model_for(names, model)]


# ---------------------------------------------------------------------------
# proteins


def soft(a: float, rc: float) -> tuple:
    """LAMMPS's ``pair_style soft``, a (1 + cos(pi r / rc)) in kT up to ``rc`` Å, as the
    (a, b, r0, rc) of a pair of this model: no push of the model's own, and a pull
    turned around, -a pi / rc, that starts at once.  It is how the beads of a
    coarse-grained protein meet each other and the lipids they have nothing to do
    with: gently, and only when they overlap."""
    r0 = 1e-6  # the model wants 0 < r0; inside it the energy stays at 2 a
    return (0.0, -float(a) * math.pi / (rc - r0), r0, float(rc))


@dataclass(frozen=True, eq=False)
class Protein:
    """A coarse-grained protein held in shape by an elastic network.

    Its coordinates are in its own frame: z = 0 where the middle of the membrane
    goes, z along the membrane's normal, and -z the side that ends up inside a
    vesicle.  ``radius`` is how far from its axis it crosses the membrane, which is
    what places it on a curved one.  Its beads are of ``kinds``, types beside the
    lipids', and ``meets`` says how a kind and a lipid's type meet, (kind, type) ->
    (a, b, r0, rc) in kT/Å and Å; a pair that is not named only pushes, at the
    set's ``A``.  Two protein beads push each other as :func:`soft` (``push`` kT up to
    ``reach`` Å), but two built closer than ``reach`` only inside the distance they
    were built at, and two joined by the network not at all."""

    name: str
    names: tuple  # each bead's
    resids: tuple
    chains: tuple
    kinds: tuple
    xyz: np.ndarray  # Å
    bonds: tuple  # (i, j, r0 Å, fc kT/Å²) of fc (r - r0)²: the network
    meets: dict
    radius: float = 0.0
    mass: float = 200.0  # of a bead, g/mol
    push: float = 25.0
    reach: float = LENGTH

    def __post_init__(self):
        n = len(self.names)
        if not (len(self.resids) == len(self.chains) == len(self.kinds) == len(self.xyz) == n):
            raise ValueError(f"{self.name}: a name, resid, chain, kind and position for each bead")
        if any(not (0 <= i < n and 0 <= j < n and i != j) for i, j, *_ in self.bonds):
            raise ValueError(f"{self.name}: the network joins beads it does not have")

    def close(self) -> list:
        """(i, j, distance) of the beads built closer than ``reach`` that the network
        does not join: the pairs that push only inside that distance."""
        from .spatial import pairs_within

        joined = {(min(i, j), max(i, j)) for i, j, *_ in self.bonds}
        i, j, d2 = pairs_within(self.xyz, self.reach)
        return [(a, b, float(np.sqrt(d))) for a, b, d in zip(i.tolist(), j.tolist(), d2.tolist(),
                                                             strict=True)
                if d < self.reach**2 and (a, b) not in joined]  # fmt: skip


def henm(table, copies: int = 1, temperature: float = TEMPERATURE) -> list:
    """The network of a heterogeneous elastic network model, for ``copies`` of one
    chain laid end to end: (i, j, r0 Å, fc kT/Å²).

    ``table`` is the fluctuation-matching result for one chain, a file or its rows of
    ``atom i, atom j, r0 (Å), K (kcal/mol/Å²)``, the atoms counted from 1 and a line
    that does not begin with a number passed over.  K is of K (r - r0)², and is
    turned into kT at ``temperature`` (K), the one it was matched at."""
    if isinstance(table, (str, Path)):
        rows = [line.split() for line in Path(table).read_text().splitlines()]
        table = [r[:4] for r in rows if len(r) >= 4 and r[0].isdigit()]
    one = [(int(i) - 1, int(j) - 1, float(r0), float(k)) for i, j, r0, k in table]
    size = max(max(i, j) for i, j, _, _ in one) + 1
    kt = KB * temperature
    return [(i + size * c, j + size * c, r0, k / kt) for c in range(copies)
            for i, j, r0, k in one]  # fmt: skip


def links(xyz, names, between, cutoff: float = 11.0, k: float = 0.1, skip=(),
          temperature: float = TEMPERATURE) -> list:  # fmt: skip
    """Weak springs between beads the network of one chain leaves apart -- two chains
    of a ring, or a chain and the lipids it holds: (i, j, r0 Å, fc kT/Å²) for every
    two beads closer than ``cutoff`` Å whose names, the earlier bead's first, are one
    of ``between``, each at the distance it is at and of ``k`` kcal/mol/Å².  A pair
    already in ``skip`` is left as it is."""
    from .spatial import pairs_within

    xyz = np.asarray(xyz, float)
    have = {(min(i, j), max(i, j)) for i, j, *_ in skip}
    want = {tuple(pair) for pair in between}
    kt = KB * temperature
    i, j, d2 = pairs_within(xyz, cutoff)
    return [
        (a, b, float(np.sqrt(d)), k / kt)
        for a, b, d in zip(i.tolist(), j.tolist(), d2.tolist(), strict=True)
        if d < cutoff**2 and (a, b) not in have and (names[a], names[b]) in want
    ]


_DATA = Path(__file__).resolve().parent / "data" / "grimemadsen"
#: Seipin's beads sit this far (Å) above the middle of its lumenal domain (residues
#: 60-219) where they cross the membrane, 60 Å from the axis: the protein was placed
#: with that middle 45 Å inside a vesicle of 300 Å.
_SEIPIN_RADIUS = 60.0
_SEIPIN_MIDDLE = 45.0 - (300.0 - math.sqrt(300.0**2 - _SEIPIN_RADIUS**2))
_PULL = (25.0, B, LENGTH, 2 * LENGTH)  # as a tail pulls a tail
_HOLD = (25.0, 1.5 * B, LENGTH, 2 * LENGTH)  # and half as hard again
_SEIPIN_KINDS = {
    # (residues, how it meets H, I, T, TGL, TGT): None, the push of every unnamed pair
    "PI": ((25, 45, 237, 257), (_HOLD, _HOLD, None, None, None)),
    "PT": ((29, 33, 37, 41, 241, 245, 249, 253), (None, None, _PULL, _HOLD, _HOLD)),
    "PG": ((161, 165), (soft(25.0, 4.0), soft(25.0, 4.0), soft(25.0, 4.0), _HOLD, _HOLD)),
}


def seipin() -> Protein:
    """Human seipin's ring of eleven, four residues to a bead, as it was simulated with
    this model's ``kim2022`` lipids (Kim et al., eLife 2022, doi:10.7554/eLife.75808).

    660 beads (``CBE``; residues 25 to 261 of each chain, A to K) and the 24
    phospholipids the ring holds in its middle (chain R; ``CHE``, ``CIE``, ``CT1``,
    ``CT2``, head to tail).  Each chain keeps its shape by a heterogeneous elastic
    network matched to its all-atom fluctuations; chains, and chains and held lipids,
    are tied by springs of 0.1 kcal/mol/Å² between beads within 11 Å.

    Its beads are of six kinds.  ``P0``, most of it, only keeps lipids from passing
    through (a push of 25 kT inside 4 Å).  ``PI``, the two ends of each transmembrane
    helix, holds the phospholipids' heads and interfaces, and ``PT``, the helices
    between, their tails and, harder, triglyceride.  ``PG``, residues 161 and 165 of
    the hydrophobic helix, holds triglyceride and nothing else.  The held lipids' tails
    (``BT``) are tails to the others, and their heads (``BH``) only push."""
    lines = (_DATA / "seipin.gro").read_text().splitlines()
    rows = lines[2 : 2 + int(lines[1])]
    resids = [int(r[:5]) for r in rows]
    names = [r[10:15].strip() for r in rows]
    xyz = 10.0 * np.array([[float(r[20:28]), float(r[28:36]), float(r[36:44])] for r in rows])
    ring = names.count("CBE")
    per = ring // 11
    chains = ["ABCDEFGHIJK"[k // per] for k in range(ring)] + ["R"] * (len(names) - ring)

    bonds = henm(_DATA / "seipin_henm.txt", copies=11)
    bonds += links(xyz, names, [("CBE", "CBE"), ("CBE", "CHE"), ("CBE", "CIE"),
                                ("CHE", "CHE"), ("CIE", "CIE")], skip=bonds)  # fmt: skip
    for head in (k for k, name in enumerate(names) if name == "CHE"):
        bonds += [(head + k, head + k + 1, LENGTH, 25.0) for k in range(3)]

    lipids = ("H", "I", "T", "TGL", "TGT")
    kinds = ["P0"] * len(names)
    meets = {("P0", t): soft(25.0, 4.0) for t in lipids}
    for kind, (where, how) in _SEIPIN_KINDS.items():
        for k, resid in enumerate(resids[:ring]):
            if resid in where:
                kinds[k] = kind
        meets.update({(kind, t): pair for t, pair in zip(lipids, how, strict=True) if pair})
    for k, name in enumerate(names):
        if name in ("CHE", "CIE"):
            kinds[k] = "BH"
        elif name in ("CT1", "CT2"):
            kinds[k] = "BT"
    meets.update({("BT", t): _PULL for t in ("T", "TGL", "TGT")})

    lumenal = np.array([60 <= r <= 219 for r in resids])
    xyz = xyz - xyz[lumenal].mean(0) - [0.0, 0.0, _SEIPIN_MIDDLE]
    return Protein("SEI", tuple(names), tuple(resids), tuple(chains), tuple(kinds), xyz,
                   tuple(bonds), meets, radius=_SEIPIN_RADIUS)  # fmt: skip


def _embed(placed, protein: Protein | None, origin, clearance: float):
    """The molecules that were laid, without those a protein at ``origin`` takes the
    place of (any bead within ``clearance`` Å of one of its), and the protein there."""
    molecules = [m for leaflet in placed for m in leaflet]
    if protein is None:
        return molecules, ()
    from scipy.spatial import cKDTree

    xyz = protein.xyz + np.asarray(origin, float)
    tree = cKDTree(xyz)
    keep = [m for m in molecules if tree.query(np.asarray(m[1]))[0].min() > clearance]
    return keep, [(protein, xyz)]


def templates(model: str | Model = DEFAULT_MODEL) -> dict[str, Lipid]:
    """Each molecule of a set as a straight chain along z, its head up and its last
    bead at z = 0: what :func:`boonza.membrane.lay` places."""
    out = {}
    molecules = (model if isinstance(model, Model) else MODELS[model]).molecules
    for name, mol in molecules.items():
        n = len(mol.beads)
        xyz = np.zeros((n, 3))
        lengths = [r for r, _ in mol.bond_terms(0.0)]  # the last bead at 0, the others above
        xyz[:, 2] = np.concatenate([np.cumsum(lengths[::-1])[::-1], [0.0]])
        out[name] = Lipid(name, list(mol.names), xyz, 0.0, [(i, i + 1) for i in range(n - 1)],
                          list(mol.beads))  # fmt: skip
    return out


def build(molecules, cell=None, model: str | Model | None = None,
          temperature: float = TEMPERATURE,
          angle: float | dict | None = None, proteins=()) -> System:  # fmt: skip
    """A system of the model's molecules with its force field: ``molecules`` are
    (name, coordinates) pairs, a molecule's beads from the head down, in Å.

    ``temperature`` (K) is what the parameters, which are in kT, are turned into
    kcal/mol at, and so the temperature to run at.  ``angle`` replaces the strength
    of a phospholipid's angles (kT/rad²) -- the model's one knob, which sets how stiff
    the membrane is -- for all of them or, as a dict, by name.  ``proteins`` are
    (:class:`Protein`, coordinates) pairs, each after the lipids and in chains of its
    own; the set is given their beads' types.
    """
    molecules = list(molecules)
    m = _resolve([name for name, _ in molecules], model)
    proteins = [(p, np.asarray(x, float).reshape(-1, 3)) for p, x in proteins]
    if proteins:
        m = m.copy(m.name)
        for p, _ in proteins:
            m.add_protein(p)
    kt = KB * temperature
    s = System(f"GrimeMadsen {m.name}")
    if cell is not None:
        s.cell = np.asarray(cell, float).reshape(3, 3) if np.ndim(cell) == 2 else np.diag(cell)
    names = [name for name, _ in molecules]
    sizes = np.array([len(m.molecules[name].beads) for name in names], np.int64)
    first = np.concatenate([[0], np.cumsum(sizes)])
    total = int(first[-1])
    chain = s.add_chain(name="L")
    res = s.add_residues(len(molecules), chain=chain, name=names,
                         resid=np.arange(1, len(molecules) + 1))  # fmt: skip
    beads = [t for name in names for t in m.molecules[name].beads]
    xyz = np.vstack([np.asarray(x, float) for _, x in molecules]) if molecules \
        else np.zeros((0, 3))  # fmt: skip
    if len(xyz) != total:
        raise ValueError("a molecule's coordinates are one row for each of its beads")
    masses = [x for name in names for x in m.molecules[name].masses(m.mass)]
    s.add_atoms(total, residue=np.repeat(res, sizes),
                name=[a for name in names for a in m.molecules[name].names],
                anum=0, charge=0.0, pos=xyz, mass=np.array(masses))  # fmt: skip
    bonds, springs, angles, bends, apart, drawn, softs = [], [], [], [], [], [], []
    for p, x in proteins:
        if len(x) != len(p.names):
            raise ValueError(f"{p.name}: its coordinates are one row for each of its beads")
        at = s.natoms
        letters = list(dict.fromkeys(p.chains))
        ids = dict(zip(letters, s.add_chains(len(letters), name=letters).tolist(), strict=True))
        where = list(zip(p.chains, p.resids, strict=True))
        new = [k for k in range(len(where)) if k == 0 or where[k] != where[k - 1]]
        res = s.add_residues(len(new), chain=np.array([ids[where[k][0]] for k in new]),
                             name=p.name, resid=np.array([where[k][1] for k in new]))  # fmt: skip
        s.add_atoms(len(x), residue=np.repeat(res, np.diff([*new, len(where)])),
                    name=list(p.names), anum=0, charge=0.0, pos=x, mass=float(p.mass))  # fmt: skip
        beads += list(p.kinds)
        bonds += [(at + i, at + j) for i, j, _, _ in p.bonds]
        springs += [(float(r0), float(fc)) for _, _, r0, fc in p.bonds]
        close = p.close()
        apart += [(at + i, at + j) for i, j, *_ in [*p.bonds, *close]]
        softs += [(at + i, at + j, p.push, d) for i, j, d in close]
        # what is drawn as a bond: a chain's beads in a row, not the whole network
        joined = {(min(i, j), max(i, j)) for i, j, *_ in p.bonds}
        drawn += [(at + k, at + k + 1) for k in range(len(where) - 1)
                  if where[k][0] == where[k + 1][0] and (k, k + 1) in joined]  # fmt: skip
    total = s.natoms

    types = m.types
    nb = s.add_nonbonded_from_schema("soft_cosine", "none")
    nb.params.add_prop("type", str)
    rows = {}
    for t in types:
        a, b, r0, rc = m.pair(t, t)
        rows[t] = nb.params.add_param(a=a * kt, b=b * kt, r0=r0, rc=rc, type=t)
    for i, t1 in enumerate(types):
        for t2 in types[i + 1 :]:
            a, b, r0, rc = m.pair(t1, t2)
            nb.overrides.set(rows[t1], rows[t2], a=a * kt, b=b * kt, r0=r0, rc=rc)
    nb.add_terms(np.arange(total)[:, None], np.array([rows[t] for t in beads], np.int64))

    given = angle if isinstance(angle, dict) else {}
    for k, name in enumerate(names):
        mol, at = m.molecules[name], int(first[k])
        n = len(mol.beads)
        bonds += [(at + i, at + i + 1) for i in range(n - 1)]
        drawn += [(at + i, at + i + 1) for i in range(n - 1)]
        springs += mol.bond_terms(m.bond)
        apart += [(at + i, at + j) for i in range(n) for j in range(i + 1, n)
                  if j - i <= mol.separation]  # fmt: skip
        # a strength given to the builder replaces a molecule's own, whatever its angles
        terms = mol.angle_terms(given.get(name, None if isinstance(angle, dict) else angle))
        keep = [i for i, (_, fc) in enumerate(terms) if fc]
        angles += [(at + i, at + i + 1, at + i + 2) for i in keep]
        bends += [terms[i] for i in keep]
    if bonds:
        s.add_bonds(np.array(drawn))
        t = s.add_table_from_schema("stretch_harm")
        rows = {x: t.params.add_param(r0=x[0], fc=x[1] * kt) for x in sorted(set(springs))}
        t.add_terms(np.array(bonds), np.array([rows[x] for x in springs], np.int64))
    if angles:
        t = s.add_table_from_schema("angle_harm")
        rows = {x: t.params.add_param(theta0=x[0], fc=x[1] * kt) for x in sorted(set(bends))}
        t.add_terms(np.array(angles), np.array([rows[x] for x in bends], np.int64))
    # the beads of a chain that do not meet, written out.  A triglyceride's are only
    # its bonded ones, in either set: it has no angles, and it is its other beads
    # pushing each other that keeps it from folding into a point. update_exclusions leaves
    # out particles without an element, which is what a bead is
    t = s.add_table_from_schema("exclusion")
    if apart:
        t.add_terms(np.array(apart, np.int64))
    if softs:  # a protein's beads that were built closer than they push from
        t = s.add_table_from_schema("pair_soft")
        rows = [t.params.add_param(a=a * kt, rc=rc) for _, _, a, rc in softs]
        t.add_terms(np.array([(i, j) for i, j, _, _ in softs]), np.array(rows, np.int64))
    # what the kT were turned into kcal/mol at, kept by a DMS file: the one temperature
    # the system can be run at (temperature_of, and boonza md --model gm, read it back)
    for ct in s.cts:
        ct[TEMPERATURE_KEY] = float(temperature)
        ct[MODEL_KEY] = m.name
    return s


def temperature_of(system: System) -> float:
    """The temperature (K) a GrimeMadsen system's parameters were turned into kcal/mol
    at, which is the one temperature to run it at: the model is set in kT, so the same
    numbers at another temperature are another model.

    :func:`build` records it in the system (a DMS file keeps it).  A system written
    before it did is read from its parameters instead: the lipids' bonds are
    ``Model.bond`` (25 kT/Å² in both sets) and a tail bead meets a tail bead with
    a = 50 kT/Å (``wen2025``) or 25 kT/Å (``kim2022``), and the two have to give the
    same temperature.  A system they do not account for -- other bonds, another
    tail -- is an error, rather than a guess.
    """
    for ct in system.cts:
        if TEMPERATURE_KEY in ct.keys() and ct[TEMPERATURE_KEY] not in ("", None):
            return float(ct[TEMPERATURE_KEY])
    funct = system.nonbonded_info.vdw_funct
    if funct.lower() != "soft_cosine":
        raise ValueError(f"not a GrimeMadsen system: its nonbonded pair is {funct or 'none'}, "
                         "not soft_cosine")  # fmt: skip
    why = ("it does not record the temperature it was built for, and its parameters do not "
           "tell it: build it again with boonza.grimemadsen, which records it")  # fmt: skip
    if "stretch_harm" not in system.table_names:
        raise ValueError(why)
    bonds = system.table("stretch_harm")
    fc = np.asarray(bonds.params["fc"], float)[np.asarray(bonds.param_ids)]
    values, counts = np.unique(np.round(fc, 9), return_counts=True)
    t_bond = float(values[np.argmax(counts)]) / (25.0 * KB)
    nb = system.table("nonbonded")
    types = list(nb.params["type"]) if "type" in nb.params.props else []
    if "T" not in types:
        raise ValueError(why)
    a_tail = float(nb.params["a"][types.index("T")])
    for kt_a in (50.0, 25.0):
        t_pair = a_tail / (kt_a * KB)
        if abs(t_pair - t_bond) <= 1e-6 * t_bond:
            return round(t_bond, 6)
    raise ValueError(why)


def bilayer(upper: dict, lower: dict | None = None, size=100.0,
            area_per_lipid: float = AREA_PER_LIPID, height: float | None = None,
            model: str | Model | None = None, temperature: float = TEMPERATURE,
            angle: float | dict | None = None, seed: int = 0,
            protein: Protein | None = None, clearance: float = 6.0) -> System:  # fmt: skip
    """A flat bilayer in the xy plane of a box with nothing else in it.

    ``upper``/``lower``: molecule name -> share in each leaflet (``lower`` is
    ``upper`` by default); ``TG`` may be one of them, and starts among the lipids as
    one of them.  The membrane is ``size`` Å square (or (x, y)), with the lipids of a
    leaflet on the lattice nearest ``area_per_lipid`` Å² each, and the box is
    ``height`` Å tall (the membrane's thickness and 100 Å by default: the model has
    no water, so the height only has to keep the membrane from its own image).

    ``protein`` (:func:`seipin`, or a :class:`Protein` of one's own) is put at the
    middle of the membrane, its -z side below, in place of every lipid that has a bead
    within ``clearance`` Å of one of its beads.
    """
    lower = upper if lower is None else lower
    key = _resolve([*upper, *lower], model)
    lx, ly = (float(size), float(size)) if np.ndim(size) == 0 else map(float, size)
    step = np.sqrt(area_per_lipid)
    nx, ny = max(1, round(lx / step)), max(1, round(ly / step))
    reach = 4 * LENGTH
    lz = 2 * reach + 100.0 if height is None else float(height)
    mid = lz / 2

    def leaf(sign, shares):
        sx, sy = lx / nx, ly / ny
        sites = np.array([((i + 0.5) * sx, (j + 0.25 + 0.5 * (i % 2)) * sy, mid)
                          for i in range(nx) for j in range(ny)])  # fmt: skip
        return sites, np.tile([0.0, 0.0, float(sign)], (len(sites), 1)), shares

    cell = np.diag([lx, ly, lz])
    placed = lay(templates(key), [leaf(1, upper), leaf(-1, lower)], None, cell, step, 0.0,
                 np.random.default_rng(seed), core=LENGTH / 2, rotations=1)  # fmt: skip
    molecules, held = _embed(placed, protein, [lx / 2, ly / 2, mid], clearance)
    return build(molecules, cell, key, temperature, angle, held)


def vesicle(outer: dict, inner: dict | None = None, radius: float = 200.0,
            area_per_lipid: float = AREA_PER_LIPID, separation: float = SEPARATION,
            padding: float = 100.0,
            model: str | Model | None = None, temperature: float = TEMPERATURE,
            angle: float | dict | None = None, seed: int = 0,
            protein: Protein | None = None, clearance: float = 6.0) -> System:  # fmt: skip
    """A vesicle, a bilayer closed on itself, at the centre of a cubic box.

    ``radius`` (Å) is the midsurface's, where the leaflets meet.  Each leaflet has as
    many lipids as ``area_per_lipid`` allows on the sphere through its middle, so the
    outer one holds more; the two middles are ``separation`` Å apart.  ``padding`` Å of
    nothing are left around the vesicle.

    ``protein`` is put at the top of the vesicle, its axis through the centre and its
    -z side inside, where the ring it crosses the membrane at (``protein.radius``)
    is on the midsurface, in place of every lipid with a bead within ``clearance`` Å.
    """
    inner = outer if inner is None else inner
    key = _resolve([*outer, *inner], model)
    reach = 4 * LENGTH
    if radius < reach + LENGTH:
        raise ValueError(f"a vesicle of these lipids needs a radius of {reach + LENGTH:.0f} Å "
                         "at least")  # fmt: skip
    edge = 2 * (radius + reach + padding)
    cell, center = np.diag([edge] * 3), np.full(3, edge / 2)
    leaves = []
    for sign, shares in ((1, outer), (-1, inner)):
        n = max(1, round(4 * np.pi * (radius + sign * separation / 2) ** 2 / area_per_lipid))
        normals = sphere_points(n)
        leaves.append((center + radius * normals, sign * normals, shares))
    placed = lay(templates(key), leaves, None, cell, np.sqrt(area_per_lipid), 0.0,
                 np.random.default_rng(seed), core=LENGTH / 2, rotations=1)  # fmt: skip
    top = [0.0, 0.0, math.sqrt(max(radius**2 - protein.radius**2, 0.0))] if protein else 0.0
    molecules, held = _embed(placed, protein, center + top, clearance)
    return build(molecules, cell, key, temperature, angle, held)


def tube(outer: dict, inner: dict | None = None, radius: float = 150.0, length: float = 200.0,
         area_per_lipid: float = AREA_PER_LIPID, separation: float = SEPARATION,
         padding: float = 100.0,
         model: str | Model | None = None, temperature: float = TEMPERATURE,
         angle: float | dict | None = None, seed: int = 0) -> System:  # fmt: skip
    """A membrane tube, a bilayer rolled about z and joined to itself across the box.

    ``radius`` (Å) is that of the bilayer's midsurface and ``length`` that of the box
    along z.  As in :func:`vesicle`, each leaflet is given the lipids that cover it at
    ``area_per_lipid`` where its own middle is, half of ``separation`` Å from the
    midsurface, so the outer one holds more.  ``padding`` Å of nothing are left
    around the tube.  Run
    it with ``coupling="axial"``, which lets the length find where the tube is free of
    stress along its axis.
    """
    inner = outer if inner is None else inner
    key = _resolve([*outer, *inner], model)
    reach = 4 * LENGTH
    if radius < reach + LENGTH:
        raise ValueError(f"a tube of these lipids needs a radius of {reach + LENGTH:.0f} Å "
                         "at least")  # fmt: skip
    edge = 2 * (radius + reach + padding)
    cell = np.diag([edge, edge, float(length)])
    step = np.sqrt(area_per_lipid)
    nz = max(1, round(length / step))
    leaves = []
    for sign, shares in ((1, outer), (-1, inner)):
        around = max(3, round(2 * np.pi * (radius + sign * separation / 2) * length
                              / area_per_lipid / nz))  # fmt: skip
        i, j = np.divmod(np.arange(around * nz), nz)
        theta = 2 * np.pi * (i + 0.5 * (j % 2)) / around  # every other ring turned half a site
        normals = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(len(theta))])
        sites = radius * normals + [edge / 2, edge / 2, 0.0]
        sites[:, 2] = (j + 0.5) * length / nz
        leaves.append((sites, sign * normals, shares))
    placed = lay(templates(key), leaves, None, cell, step, 0.0,
                 np.random.default_rng(seed), core=LENGTH / 2, rotations=1)  # fmt: skip
    return build([m for leaflet in placed for m in leaflet], cell, key, temperature, angle)


def bulk(numbers: dict, model: str | Model | None = None, temperature: float = TEMPERATURE,
         angle: float | dict | None = None, seed: int = 0) -> System:  # fmt: skip
    """A periodic box of molecules and nothing else: ``numbers`` of each, name -> count.

    They start on a lattice, a bead apart sideways and end to end, in a box as near a
    cube as the count allows, each pointing up or down at random; a constant-pressure
    run then finds the liquid's own density.
    """
    key = _resolve(numbers, model)
    names = [name for name, n in numbers.items() for _ in range(int(n))]
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    temps = templates(key)
    long = 4 * LENGTH
    layers = max(1, round((len(names) * LENGTH**2 / long**2) ** (1 / 3)))
    per = -(-len(names) // layers)
    nx = max(1, int(np.ceil(np.sqrt(per))))
    ny = -(-per // nx)
    cell = np.diag([nx * LENGTH, ny * LENGTH, layers * long])
    out = []
    for k, name in enumerate(names):
        layer, rest = divmod(k, per)
        i, j = divmod(rest, ny)
        xyz = temps[name].xyz + [0.0, 0.0, LENGTH / 2]
        if rng.random() < 0.5:
            xyz = xyz * [1, 1, -1] + [0.0, 0.0, long]
        out.append((name, xyz + [(i + 0.5) * LENGTH, (j + 0.5) * LENGTH, layer * long]))
    return build(out, cell, key, temperature, angle)


# ---------------------------------------------------------------------------
# running


def simulation(system: System, temperature: float = TEMPERATURE, timestep: float = TIMESTEP,
               friction: float = FRICTION, coupling: str | None = None, pressure: float = 0.0,
               tension: float = 0.0, barostat_every: int = 25, platform: str | None = None,
               seed: int = 0):  # fmt: skip
    """An OpenMM Simulation of a GrimeMadsen lipid system: Langevin dynamics at ``temperature`` (K)
    with a ``timestep`` of 50 fs and a thermostat time of 100 ps, as the model is run.

    ``coupling``: None keeps the box (the way to run a vesicle, or a flat membrane at
    a chosen area); ``"membrane"`` lets x and y change together against ``tension``
    (bar nm; 0 is a membrane free of tension) with z fixed, since there is nothing
    above the membrane to press on it; ``"isotropic"`` scales the whole box against
    ``pressure`` (bar), for a bulk liquid; ``"axial"`` lets z alone change against
    ``pressure``, for a tube along z (0: free of stress along its axis).
    """
    import openmm as mm
    import openmm.unit as u

    from .md.platforms import create_simulation
    from .omm import to_openmm

    top, omm, pos = to_openmm(system, nonbonded_method="CutoffPeriodic")
    if coupling == "membrane":
        b = mm.MonteCarloMembraneBarostat
        omm.addForce(b(pressure * u.bar, tension * u.bar * u.nanometer, temperature * u.kelvin,
                       b.XYIsotropic, b.ZFixed, barostat_every))  # fmt: skip
    elif coupling == "isotropic":
        omm.addForce(mm.MonteCarloBarostat(pressure * u.bar, temperature * u.kelvin,
                                           barostat_every))  # fmt: skip
    elif coupling == "axial":
        p = mm.Vec3(pressure, pressure, pressure) * u.bar
        omm.addForce(mm.MonteCarloAnisotropicBarostat(p, temperature * u.kelvin, False, False,
                                                      True, barostat_every))  # fmt: skip
    elif coupling is not None:
        raise ValueError("coupling is None, 'membrane', 'isotropic' or 'axial', "
                         f"not {coupling!r}")  # fmt: skip
    for f in omm.getForces():
        if hasattr(f, "setRandomNumberSeed"):
            f.setRandomNumberSeed(seed + 1)
    integrator = mm.LangevinMiddleIntegrator(temperature * u.kelvin, friction / u.picosecond,
                                             timestep * u.picosecond)  # fmt: skip
    integrator.setRandomNumberSeed(seed + 1)
    sim, _ = create_simulation(top, omm, integrator, platform, "mixed")
    sim.context.setPositions(pos)
    return sim


def start(sim, temperature: float = TEMPERATURE, seed: int = 0, tolerance: float = 10.0,
          iterations: int = 5000, warm_up: int = 1000) -> None:  # fmt: skip
    """Minimize, give velocities, and step up to the simulation's own step by way of a
    tenth and a third of it, ``warm_up`` steps each: a lattice is not a membrane yet."""
    import openmm.unit as u

    sim.minimizeEnergy(tolerance=tolerance, maxIterations=iterations)
    sim.context.setVelocitiesToTemperature(temperature * u.kelvin, seed + 1)
    dt = sim.integrator.getStepSize()
    for part in (0.1, 0.3):
        sim.integrator.setStepSize(dt * part)
        sim.step(warm_up)
    sim.integrator.setStepSize(dt)


def state(sim, system: System | None = None):
    """(positions Å, cell Å) of a simulation now; with ``system``, put into it too."""
    import openmm.unit as u

    st = sim.context.getState(getPositions=True)
    xyz = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
    cell = np.array(st.getPeriodicBoxVectors().value_in_unit(u.angstrom))
    if system is not None:
        system.positions = xyz
        system.cell = cell
    return xyz, cell


# ---------------------------------------------------------------------------
# measuring


def area_derivative(sim, epsilon: float = 1e-4) -> float:
    """dU/dA (kcal/mol/Å²) at constant volume, for the simulation's state now: the
    energy's change as x and y stretch by a factor and z shrinks by its square, every
    bead moved with the box.

    Its average over a run is the tension of whatever lies across z -- a membrane's,
    or twice a liquid slab's, which has two faces -- since at constant volume the
    beads' motion adds nothing to it.
    """
    import openmm as mm
    import openmm.unit as u

    ctx = sim.context
    st = ctx.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    box = np.array(st.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    energy = []
    for sign in (1, -1):
        f = 1 + sign * epsilon
        scale = np.array([np.sqrt(f), np.sqrt(f), 1 / f])
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*(row * scale)) for row in box])
        ctx.setPositions(pos * scale)
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        energy.append(e.value_in_unit(u.kilocalorie_per_mole))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(pos)
    area = box[0, 0] * box[1, 1] * 100.0  # Å²
    return (energy[0] - energy[1]) / (2 * epsilon * area)


#: 1 kcal/mol/Å² in mN/m.
MN_PER_M = 4184.0 / 6.02214076e23 * 1e20 * 1e3


@dataclass(frozen=True, eq=False)
class Cluster:
    """Molecules that are together: which, where, and what shape they make.

    ``residues`` are the molecules (residue indices of the system) and ``atoms`` their
    beads, with ``xyz`` (Å) the beads' positions made whole, so that a cluster lying
    across the edge of the box is in one piece.  ``total`` is how many molecules of
    its kind the system has."""

    residues: np.ndarray
    atoms: np.ndarray
    xyz: np.ndarray
    total: int

    @property
    def size(self) -> int:
        """How many molecules."""
        return len(self.residues)

    @property
    def share(self) -> float:
        """Its molecules out of all of their kind: the largest cluster's is how far
        nucleation has gone."""
        return self.size / self.total

    @property
    def center(self) -> np.ndarray:
        return self.xyz.mean(0)

    @property
    def gyration(self) -> np.ndarray:
        """The gyration tensor's three eigenvalues (Å²), largest first."""
        d = self.xyz - self.center
        return np.linalg.eigvalsh(d.T @ d / len(d))[::-1].clip(min=0.0)

    @property
    def radii(self) -> np.ndarray:
        """Its extent along its three principal axes (Å), longest first: the root mean
        square distance of its beads from the centre, along each."""
        return np.sqrt(self.gyration)

    @property
    def radius_of_gyration(self) -> float:
        return float(np.sqrt(self.gyration.sum()))

    @property
    def anisotropy(self) -> float:
        """The relative shape anisotropy, kappa² = 1 - 3 (l1 l2 + l2 l3 + l3 l1) /
        (l1 + l2 + l3)² of the gyration tensor's eigenvalues: 0 for a ball, 1/4 for a
        flat disc, 1 for a line."""
        a, b, c = self.gyration
        return float(1 - 3 * (a * b + b * c + c * a) / (a + b + c) ** 2) if a > 0 else 0.0


class Clusters:
    """What :func:`clusters` finds: the clusters, largest first, and what is in none.

    It is a sequence -- ``found[0]`` is the largest cluster, ``found[1]`` the second,
    ``len(found)`` how many there are -- of :class:`Cluster`.  ``sizes`` and ``shares``
    are theirs in that order, ``unclustered`` the molecules (residue indices) that are
    in no cluster, and ``total`` all the molecules of the kind."""

    def __init__(self, found, unclustered, total: int):
        self._found = tuple(found)
        self.unclustered = np.asarray(unclustered, np.int64)
        self.total = int(total)

    def __len__(self) -> int:
        return len(self._found)

    def __getitem__(self, k):
        return self._found[k]

    def __iter__(self):
        return iter(self._found)

    def __repr__(self) -> str:
        return (f"Clusters(sizes={self.sizes.tolist()}, unclustered={len(self.unclustered)}, "
                f"total={self.total})")  # fmt: skip

    @property
    def sizes(self) -> np.ndarray:
        """Molecules in each cluster, largest first."""
        return np.array([c.size for c in self._found], np.int64)

    @property
    def shares(self) -> np.ndarray:
        """Each cluster's molecules out of all of the kind."""
        return self.sizes / self.total if self.total else np.zeros(0)

    @property
    def clustered(self) -> int:
        """Molecules that are in some cluster."""
        return int(self.sizes.sum())

    @property
    def unclustered_share(self) -> float:
        """The molecules in no cluster out of all of the kind: what is still dissolved."""
        return len(self.unclustered) / self.total if self.total else 0.0

    def size(self, k: int) -> int:
        """Molecules in the k-th largest cluster, 0 where there are fewer clusters: a
        number to plot against time whatever a frame holds."""
        return self._found[k].size if 0 <= k < len(self._found) else 0

    def share(self, k: int = 0) -> float:
        """The k-th largest cluster's share of the kind, 0 where there is none; the
        largest's (k = 0) is how far nucleation has gone."""
        return self.size(k) / self.total if self.total else 0.0


def clusters(system: System, positions=None, cell=None, name: str = "TG",
             cutoff: float = 20.0, minimum: int = 2) -> Clusters:  # fmt: skip
    """Every cluster of the ``name`` molecules, largest first, and the molecules in none.

    Two molecules are together when their first beads (a triglyceride's glycerol) are
    within ``cutoff`` Å, across the box's edges too, and a cluster is everything joined
    that way that has ``minimum`` molecules at least; what is left is ``unclustered``.
    ``positions`` and ``cell`` (Å) are a frame of a run, the system's own by default.

        found = gm.clusters(s)
        found[0].size, found[0].share     # the largest: molecules, and out of all TG
        found[0].anisotropy               # its shape: 0 a ball, 1/4 a disc, 1 a line
        found.sizes                       # every cluster's size, largest first
        len(found.unclustered)            # the triglyceride that is in none
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    from .spatial import pairs_within

    xyz = np.asarray(system.positions if positions is None else positions, float)
    cell = np.asarray(system.cell if cell is None else cell, float)
    residue = np.asarray(system.atoms["residue"])
    resname = np.asarray(system.residues["name"])[residue]
    which, starts, counts = np.unique(residue, return_index=True, return_counts=True)
    mine = resname[starts] == name
    which, heads, counts = which[mine], starts[mine], counts[mine]  # each molecule's first bead
    n = len(heads)
    if n == 0:
        return Clusters([], [], 0)
    periodic = bool(cell.any())
    i, j, _ = pairs_within(xyz[heads], cutoff, cell=cell if periodic else None)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False)
    inverse = np.linalg.inv(cell) if periodic else None

    def nearest(d):  # a displacement, to the nearest image
        return d - np.round(d @ inverse) @ cell if periodic else d

    found = []
    for label in np.flatnonzero(np.bincount(labels) >= max(int(minimum), 1)):
        members = np.flatnonzero(labels == label)
        order, before = breadth_first_order(graph, members[0], directed=False)
        whole = {int(order[0]): xyz[heads[order[0]]]}
        for k in order[1:].tolist():  # each head from the one it was reached from
            whole[k] = whole[int(before[k])] + nearest(xyz[heads[k]] - xyz[heads[before[k]]])
        atoms = np.concatenate([np.arange(heads[k], heads[k] + counts[k]) for k in members])
        at = np.concatenate([np.repeat(whole[int(k)][None], counts[k], 0) for k in members])
        first = np.concatenate([np.repeat(heads[k], counts[k]) for k in members])
        found.append(Cluster(which[members], atoms, at + nearest(xyz[atoms] - xyz[first]), n))
    found.sort(key=lambda c: -c.size)
    taken = np.concatenate([c.residues for c in found]) if found else np.zeros(0, np.int64)
    return Clusters(found, np.setdiff1d(which, taken), n)
