# API reference

Generated from the code by `docs/gen_reference.py`; see the [guide](index.md) for explanations and examples.

## Files

### `boonza.load(path, *trajectories, format: 'str | None' = None, **kwargs)`

Read a system from ``path``; the format comes from the extension unless given.

Trajectory files after ``path`` are read as one, in the order given, and kept as
``system.trajectory``: ``boonza.load("system.dms", "run1.xtc", "run2.xtc")``.
Their atoms must be the system's.  The system's own positions stay those of
``path``; frame 0 is ``system.trajectory[0]``.

### `boonza.save(system, path, format: 'str | None' = None, **kwargs) -> 'None'`

Write ``system`` to ``path``; the format comes from the extension unless given.

### `boonza.open_trajectory(path, system=None, format: 'str | None' = None) -> 'Trajectory'`

Open a trajectory: DCD, XTC, TRR, Amber NetCDF, or Desmond DTR/STK.

``path`` may be a list of files, read as one in that order
(:class:`ChainedTrajectory`).  With ``system`` the atom counts must agree.

### `boonza.open_writer(path, natoms: 'int', format: 'str | None' = None, **kwargs)`

A DCD, XTC, TRR or Amber NetCDF writer:
``with open_writer(p, n) as w: w.write(positions, box)``.

### `class boonza.Trajectory(path, system=None)`

Base class; formats implement ``_read(indices) -> Frames`` for all atoms.

### `class boonza.Frames(indices: 'np.ndarray', positions: 'np.ndarray', boxes: 'np.ndarray', times: 'np.ndarray', steps: 'np.ndarray') -> None`

A block of frames: positions (nframes, natoms, 3), boxes (nframes, 3, 3), ...

### `class boonza.Frame(index: 'int', positions: 'np.ndarray', box: 'np.ndarray', time: 'float', step: 'int') -> None`

One frame: positions (natoms, 3), box (3, 3), time (ps) and MD step.

### `class boonza.DMSError(...)`

Malformed or unsupported DMS content.

## System and handles

### `class boonza.System(name: 'str' = '')`

A molecular system: atoms, bonds, residues, chains, cts and force-field tables.

### `class boonza.AtomSel(system, ids)`

An ordered set of atoms from one system.

### `class boonza.Atom(system, id)`

### `class boonza.Bond(system, id)`

### `class boonza.Residue(system, id)`

### `class boonza.Chain(system, id)`

### `class boonza.Ct(system, id)`

A namespace of chains, plus free-form key/value properties.

### `class boonza.StaleHandleError(...)`

A handle was used after the indices it refers to were renumbered.

### `class boonza.NonbondedInfo(vdw_funct: 'str' = '', vdw_rule: 'str' = '', es_funct: 'str' = '') -> None`

NonbondedInfo(vdw_funct: 'str' = '', vdw_rule: 'str' = '', es_funct: 'str' = '')

## Force-field tables

### `class boonza.TermTable(name: 'str', natoms: 'int', category: 'str' = 'bond', params=None, system=None)`

Interactions of fixed arity, each pointing at one param row.

### `class boonza.Term(table: 'TermTable', id: 'int')`

One interaction in a TermTable.

### `class boonza.ParamTable()`

Rows of parameters; columns are named properties.

### `class boonza.Param(table: 'ParamTable', id: 'int')`

One row of a ParamTable.

### `class boonza.OverrideTable()`

Pairwise replacement parameters, keyed by a pair of param ids (NBFIX-style).

### `boonza.TERM_SCHEMAS`

83 entries: `alchemical_angle_harm`, `alchemical_angle_harm_soft`, `alchemical_dihedral_trig`, `alchemical_dihedral_trig_soft`, `alchemical_improper_harm`, `alchemical_improper_harm_soft`, `alchemical_pair_12_6_es`, `alchemical_pair_exp_6_es`, `alchemical_softstretch_harm`, `alchemical_stretch_harm`, `alchemical_stretch_morse`, `alchemical_torsiontorsion_cmap`, `angle_anharm`, `angle_cosine_harm`, `angle_fbhw`, `angle_harm`, `angle_linear`, `angle_quartic`, `angle_restricted`, `constraint_ah1`, `constraint_ah1R`, `constraint_ah2`, `constraint_ah2R`, `constraint_ah3`, `constraint_ah3R`, `constraint_ah4`, `constraint_ah4R`, `constraint_ah5`, `constraint_ah6`, `constraint_ah7`, `constraint_ah8`, `constraint_hoh`, `dihedral6_trig`, `dihedral_fourier`, `dihedral_periodic`, `dihedral_trig`, `exclusion`, `improper_anharm`, `improper_fbhw`, `improper_harm`, `inplanewag_harm`, `pair_12_6_es`, `pair_buf14_7_es`, `pair_exp_6_es`, `pair_soft`, `pair_softcore_es`, `posre_fbhw`, `posre_harm`, `pseudopol_fermi`, `rigid_explicit2`, `rigid_explicit3`, `rigid_explicit4`, `rigid_explicit5`, `rigid_explicit6`, `rigid_explicit7`, `rigid_explicit8`, `rigid_explicit9`, `softened_stretch_harm`, `softstretch_harm`, `stretch_anharm`, `stretch_harm`, `stretch_morse`, `stretchbend_harm`, `torsiontorsion_cmap`, `virtual_fdat3`, `virtual_lc1`, `virtual_lc2`, `virtual_lc2n`, `virtual_lc3`, `virtual_lc3n`, `virtual_lc4`, `virtual_lc4n`, `virtual_lc5`, `virtual_lc5n`, `virtual_lc6`, `virtual_lc6n`, `virtual_lc7`, `virtual_lc7n`, `virtual_midpoint`, `virtual_out3`, `virtual_out3n`, `virtual_sp3`, `wilson_harm`

### `boonza.NONBONDED_SCHEMAS`

5 entries: `polynomial_cij`, `soft_cosine`, `vdw_12_6`, `vdw_exp_6`, `vdw_exp_6s`

### `boonza.update_exclusions(system, separation: 'int' = 3, pair_scales=None) -> 'None'`

Replace the exclusion table (and, with ``pair_scales``, the 1-4 pairs) from the bonds.

## Reports and checks

### `boonza.describe(system, atoms=None, terms: 'str' = 'any', pairs: 'bool | None' = None, tables=None) -> 'ForceFieldReport'`

Force-field report for ``atoms`` (indices, AtomSel or selection string).

``terms="any"`` lists every term touching one of the atoms; ``"all"``
only terms whose atoms are all chosen.  ``pairs`` lists every pair of
chosen atoms (default: when at most 30 atoms are chosen).  ``tables``
limits the term tables reported.

### `class boonza.ForceFieldReport(nonbonded_info: 'dict', atoms: 'list[dict]', pairs: 'list[dict]' = <factory>, terms: 'dict[str, list[dict]]' = <factory>) -> None`

Rows describing the force field of a set of atoms (see ``describe``).

### `boonza.validate(system, strict: 'bool' = False, max_ring: 'int' = 10) -> 'list[Problem]'`

Problems found in ``system`` (empty when it passes); see the module docstring.

### `class boonza.Problem(check: 'str', message: 'str', atoms: 'tuple[int, ...]' = ()) -> None`

One failed check: its name, a message and the atoms involved.

### `boonza.find_knots(system, max_cycle_size=None, selection='all', ignore_excluded_knots=False, positions=None, cell=None) -> 'list[tuple]'`

Bonds passing through rings, as msys dms-find-knot.

Returns ``(ring, bond, idx)`` tuples: ``bond`` (i, j) crosses the
triangle ring[0], ring[idx], ring[idx + 1].  Rings come from ``sssr``
over the selected atoms, limited to ``max_cycle_size`` atoms; bonds
within 10 Å of a ring are tested.  The search is repeated with the
system shifted by half a box to catch knots across periodic boundaries.
``ignore_excluded_knots`` skips bonds whose atoms are excluded from every
ring atom (needs an exclusion table).

### `boonza.diff(a, b, atom_map=None, rtol: 'float' = 1e-06, atol: 'float' = 1e-09, positions: 'bool' = True, tables=None, canonical: 'bool' = False) -> 'list[Difference]'`

Differences between systems ``a`` and ``b`` (empty when they match).

``positions=False`` ignores coordinates, velocities and the cell;
``tables`` limits the force-field tables compared.  ``canonical``
compares force fields made by different programs: see :func:`canonical_forcefield`.

### `class boonza.Difference(kind: 'str', message: 'str') -> None`

One difference: what kind of data differs and how.

## Molecules and rings

### `boonza.distinct_fragments(system) -> 'dict[int, list[int]]'`

{representative fragment id: fragment ids of all identical molecules}.

### `boonza.sssr(system, atoms=None, all_relevant: 'bool' = False) -> 'list[list[int]]'`

Smallest set of smallest rings among ``atoms`` (default all), as msys GetSSSR.

The SSSR is not unique; ``all_relevant`` returns the union of all such
sets (every relevant cycle).  Each ring lists its atoms in ring order.

### `boonza.ring_systems(system, rings) -> 'list[list[int]]'`

Group ``rings`` into fused systems sharing bonds (msys RingSystems); ring indices.

## Geometry

### `class boonza.Glue(system, glue=None, center=None, fit=None, reference=None, whole='all', wrap: 'bool' = True, weights=None)`

Per-frame periodic fixing; see the module docstring.

``glue``: selection or list of selections (strings or atom indices); the
molecules touching each one are kept together.  ``center``: atoms whose
center the box is wrapped around; when they are more than ``CENTER_GLUE_MAX``
molecules their periodic center is put in the middle of the box, along each
axis they do not fill.  ``fit``: atoms superposed onto
``reference`` (positions of all atoms or of the fit atoms; the first
processed frame when None).  ``whole``: atoms to make whole ("all", a
selection, or None to skip).  ``weights``: "mass" or None for fitting.

### `boonza.make_whole(system, positions=None, box=None) -> 'np.ndarray'`

Positions with every bonded molecule unbroken across the box (a copy).

## Superposition

### `boonza.matchmaker(mobile, reference, mobile_chain=None, reference_chain=None, cutoff=2.0, ss=True, apply: 'bool' = True, **nw_options) -> 'MatchResult'`

Superpose ``mobile`` onto ``reference`` (Systems) by sequence alignment, ChimeraX style.

``mobile_chain``/``reference_chain``: chain index or chain name; by
default every pair of chains with sequence is tried and the best
alignment score wins.  ``ss``: use secondary structure from
``chimerax_ss`` (True; unknown for coarse-grained residues), none (False), or a
dict {system id: per-residue H/S/O array}.  ``cutoff=None`` fits all pairs without pruning.
Extra keywords go to ``needleman_wunsch`` (``gap_open``, ``ss_fraction``, ...).
``apply`` moves ``mobile`` (positions and cell).  A coarse-grained protein
(Martini, SIRAH) pairs by its backbone beads, onto another or an all-atom one.

### `class boonza.MatchResult(rotation: 'np.ndarray', translation: 'np.ndarray', rmsd: 'float', full_rmsd: 'float', score: 'float', mobile_atoms: 'np.ndarray', reference_atoms: 'np.ndarray', kept: 'np.ndarray', mobile_chain: 'int', reference_chain: 'int', aligned_mobile: 'str' = '', aligned_reference: 'str' = '', extra: 'dict' = <factory>) -> None`

Outcome of ``matchmaker``: the transform and the residue and atom pairing.

### `boonza.needleman_wunsch(seq1, seq2, ss1=None, ss2=None, matrix=None, gap_open=12.0, gap_extend=1.0, ss_fraction=0.3, ss_scores=None, gap_open_helix=18.0, gap_open_strand=18.0, gap_open_other=6.0)`

ChimeraX Needleman-Wunsch: (score, matched positions in seq1, in seq2).

``ss1``/``ss2`` are strings of H (helix), S (strand), O (other) or blank
(unknown), one per residue; without them only the similarity matrix and
the plain gap penalties are used.  Penalties are given as positive numbers.

### `boonza.chimerax_ss(system, positions=None, energy_cutoff: 'float' = -0.5, min_helix_len: 'int' = 3, min_strand_len: 'int' = 3) -> 'np.ndarray'`

Per-residue secondary structure 'H' (helix), 'S' (strand) or 'O', as ChimeraX assigns it.

A port of ChimeraX's own Kabsch-Sander implementation (atomstruct
CompSS.cpp, Copyright Regents of the University of California, LGPL 2.1),
which matchmaker uses to guide sequence alignment.  It differs from
``dssp`` (the mdtraj DSSP 2.2 port): hydrogens named H are used when
present, residues are consecutive in residue order (bonded neighbors get
rebuilt imide hydrogens), helices of any kind (3-10, alpha, pi) count,
beta bulges merge ladders, ladders shorter than ``min_strand_len`` are
dropped, and a helix overrides a strand.

### `boonza.cealign(mobile, reference, sel=None, ref_sel=None, window: 'int' = 8, max_gap: 'int' = 30, apply: 'bool' = True) -> 'CEResult'`

Superpose ``mobile`` onto ``reference`` (Systems) by CE structural alignment.

Like PyMOL's cealign, no sequence similarity is needed.  ``sel`` and
``ref_sel`` restrict the atoms considered (e.g. "chain A"); guide atoms
are CA (and C4' for nucleotides), or for a backbone without residues (a peptide
mimic drawn as one ligand) the atoms of it that stand where alpha carbons would.
A chain shorter than two windows is compared with a shorter window, down to 4
(CE's statistics are for 8: such an alignment has no z-score to speak of).
``apply`` moves ``mobile``.

### `class boonza.CEResult(rotation: 'np.ndarray', translation: 'np.ndarray', rmsd: 'float', z_score: 'float', mobile_atoms: 'np.ndarray', reference_atoms: 'np.ndarray') -> None`

Outcome of ``cealign``: transform, fit and the paired guide atoms.

### `boonza.ce_align(reference, mobile, window: 'int' = 8, max_gap: 'int' = 30, final_optimization: 'bool' = True)`

Align ``mobile`` onto ``reference`` (C-alpha coordinates, (n, 3) arrays) by CE.

Returns (reference indices, mobile indices, RMSD, rotation, translation,
z-score); ``mobile @ rotation.T + translation`` superposes the mobile
coordinates.  As in Biopython, the longest paths are ranked by RMSD and
a significant alignment (z >= 3.5) is refined by shifting each aligned
position by up to half a window.

### `boonza.superpose(mobile, reference, sel: 'str' = 'protein and name CA', ref_sel: 'str | None' = None, match: 'str' = 'sequence', cutoff: 'float | None' = 2.0, iterations: 'int' = 50, apply: 'bool' = True) -> 'Superposition'`

Superpose ``mobile`` onto ``reference`` (Systems) using the selected atoms.

``match="sequence"`` pairs one atom per residue by aligning residue
sequences; ``match="order"`` pairs the selections in order.  With
``cutoff``, the pairs farthest apart after a fit are pruned, at most 10%
per cycle and only those beyond ``cutoff`` (like ChimeraX matchmaker),
and the fit is repeated until none are beyond it.  ``apply`` moves
``mobile`` (positions and cell).

### `boonza.kabsch(mobile, target, weights=None) -> 'tuple[np.ndarray, np.ndarray]'`

Rotation R and translation t minimizing |mobile @ R.T + t - target| (weighted).

### `boonza.rmsd(a, b, weights=None, superpose: 'bool' = False) -> 'float'`

RMSD between two sets of positions, optionally after the best rigid fit.

## Sequences

### `boonza.align_sequences(a, b, mode: 'str' = 'global', matrix=None, gap_open: 'float' = 10.0, gap_extend: 'float' = 0.5, end_gaps: 'bool' = True, chain_a=None, chain_b=None) -> 'SequenceAlignment'`

Align two sequences (strings, or Systems with ``chain_a``/``chain_b``).

``matrix``: {(x, y): score} (default BLOSUM-62).  ``gap_open`` and
``gap_extend`` are positive penalties.  See the module docstring for the
scoring and the statistics.

### `class boonza.SequenceAlignment(seq_a: 'str', seq_b: 'str', aligned_a: 'str', aligned_b: 'str', score: 'float', mode: 'str', pairs: 'np.ndarray', positive: 'int') -> None`

A pairwise alignment: gapped strings, score, paired positions and statistics.

### `boonza.sequence(system, chain=None) -> 'str'`

One-letter sequence of a chain (index or name) of amino acids and nucleotides.

### `boonza.identity_matrix(sequences, metric: 'str' = 'identity', **kwargs) -> 'np.ndarray'`

Pairwise ``metric`` ("identity", "similarity" or "identity_shorter") of sequences.

## Analysis

### `boonza.rmsd_trajectory(system, positions=None, sel='all', reference=None, weights=None, fit: 'bool' = True) -> 'np.ndarray'`

RMSD (Å) of the ``sel`` atoms in each frame to ``reference`` (MDAnalysis RMSD).

``reference``: positions of all atoms or of the selected atoms (default:
the first frame).  With ``fit`` each frame is optimally superposed first.
``weights``: None, "mass" or per-atom weights.

### `boonza.rmsf(system, positions=None, sel='all') -> 'np.ndarray'`

Root mean square fluctuation (Å) of each ``sel`` atom about its mean position.

As MDAnalysis RMSF, frames are used as given: superpose them first
(e.g. with ``boonza.Glue(fit=...)``) to remove overall motion.

### `boonza.radius_of_gyration(system, positions=None, sel='all', weights='mass') -> 'np.ndarray'`

Radius of gyration (Å) per frame.

``weights="mass"``: about the center of mass, as MDAnalysis;
``weights=None``: equal weights about the centroid, as mdtraj's default.
Systems without masses (e.g. from PDB files) use element masses as
MDAnalysis guesses them.

### `boonza.rdf(system, g1, g2, positions=None, nbins: 'int' = 75, range=(0.0, 15.0), norm: 'str' = 'rdf', exclusion_block=None, exclude_same=None)`

Radial distribution function between groups ``g1`` and ``g2`` (MDAnalysis InterRDF).

Returns (bin centers, rdf, edges, counts).  ``norm``: "rdf" (g(r), using
the average box volume), "density" (single-particle density) or "none"
(counts).  ``exclusion_block=(nA, nB)`` drops pairs within consecutive
blocks of nA and nB atoms (e.g. the same molecule); ``exclude_same`` drops
pairs in the same "residue", "chain" or "fragment".

### `boonza.residue_contacts(system, positions=None, contacts='all', scheme: 'str' = 'closest-heavy', ignore_nonprotein: 'bool' = True, periodic: 'bool' = True)`

Residue-residue distances (Å) per frame, as mdtraj compute_contacts.

``contacts="all"``: pairs of residues in the same chain at least three
apart (only residues with a CA atom when ``ignore_nonprotein``), or an
(n, 2) array of residue indices.  ``scheme``: "ca" (CA-CA), "closest"
(closest atoms) or "closest-heavy" (closest non-hydrogen atoms).
Returns (distances of shape (nframes, npairs), residue pairs).

### `boonza.sasa(system, positions=None, probe_radius: 'float' = 1.4, n_sphere_points: 'int' = 960, mode: 'str' = 'atom', atoms=None, radii=None) -> 'np.ndarray'`

Solvent accessible surface area (Å^2) per atom or residue, per frame (mdtraj).

``radii``: {element symbol: radius in Å} overriding mdtraj's defaults.
``atoms``: compute only these atoms (others report -1, as mdtraj);
they are still occluded by every atom.  Frames are not made whole.

### `boonza.hbonds(system, positions=None, box=None, donors=None, hydrogens=None, acceptors=None, d_a_cutoff: 'float' = 3.0, angle_cutoff: 'float' = 150.0, between=None) -> 'HBonds'`

Hydrogen bonds by MDAnalysis HydrogenBondAnalysis criteria.

``positions``: one frame (natoms, 3), several (nframes, natoms, 3), or a
Frames/Trajectory block; the system's own positions and cell by default.
``box``: 3x3 cell (or one per frame) when ``positions`` has none.
``donors``/``hydrogens``/``acceptors``: selections or indices; defaults are
N and O donors bonded to hydrogens and N and O acceptors.  ``between``:
a pair of selections, or a list of pairs, to keep only bonds across them.

### `class boonza.HBonds(frame: 'np.ndarray', donor: 'np.ndarray', hydrogen: 'np.ndarray', acceptor: 'np.ndarray', distance: 'np.ndarray', angle: 'np.ndarray', nframes: 'int') -> None`

Hydrogen bonds found over frames; one entry per bond per frame.

### `boonza.baker_hubbard(system, positions=None, box=None, freq: 'float' = 0.1, exclude_water=True, distance_cutoff: 'float' = 2.5, angle_cutoff: 'float' = 120.0) -> 'np.ndarray'`

(donor, hydrogen, acceptor) triplets bonded in more than ``freq`` of frames (mdtraj).

Criterion: hydrogen-acceptor distance under ``distance_cutoff`` Å and
donor-hydrogen-acceptor angle above ``angle_cutoff`` degrees.

### `boonza.wernet_nilsson(system, positions=None, box=None, exclude_water=True) -> 'list[np.ndarray]'`

Per frame, (donor, hydrogen, acceptor) triplets by the Wernet-Nilsson cone (mdtraj).

Criterion: donor-acceptor distance under 3.3 Å - 0.00044 Å/deg^2 * theta^2,
with theta the hydrogen-donor-acceptor angle under 45 degrees.

### `boonza.dssp(system, positions=None, simplified: 'bool' = False, box=None, breaks: 'bool' = True) -> 'np.ndarray'`

DSSP codes, shape (nframes, nresidues).

``positions``: one frame, a (nframes, natoms, 3) array, a Frames block or
a Trajectory (read chunk by chunk, backbone atoms only).  ``box``: a (3, 3)
box or one per frame (Å) for minimum-image distances; Frames and
trajectories use their own boxes unless ``box`` is given (``box=False``
ignores them).  ``breaks``: cut chains at C-N gaps over 2.5 Å as the
DSSP program does (False: topology chains only, as mdtraj).

### `boonza.backbone_dihedrals(system, positions=None, box=None) -> 'BackboneDihedrals'`

Backbone phi, psi and omega per residue in degrees, each (nframes, nresidues).

phi(i) = C(i-1)-N(i)-CA(i)-C(i), psi(i) = N(i)-CA(i)-C(i)-N(i+1) and
omega(i) = CA(i-1)-C(i-1)-N(i)-CA(i), the peptide bond before residue i,
as mdtraj and the PDB define them.  Residues are linked when consecutive
in one chain with C-N under 2.5 Å in the first frame (the DSSP break
rule); angles lacking a linked neighbor or a backbone atom are NaN.
``box`` (3x3, Å) applies the minimum image to each bond vector.

### `boonza.backbone_hbonds(system, positions=None, box=None, breaks: 'bool' = True)`

Kabsch-Sander backbone H-bonds of one frame: (donor residue, acceptor residue, kcal/mol).

``box`` and ``breaks`` as in ``dssp``.

### `boonza.kinase_state(system, chain=None, lys=None, glu=None, dfg=None, positions=None) -> 'KinaseState'`

The :class:`KinaseState` of the one kinase domain in ``system``; arguments as
:func:`kinase_states`.  Raises when there is none, or more than one (name a chain).

### `boonza.kinase_states(system, chain=None, lys=None, glu=None, dfg=None, positions=None) -> 'list'`

The :class:`KinaseState` of every kinase domain in ``system`` (or in ``chain``,
an index or a name): an empty list when there is none.

``lys``, ``glu`` and ``dfg`` are the residue numbers of the β3 Lys, the αC Glu and
the DFG Asp, for a kinase whose motifs are not the usual ones or that has another
residue there (a Lys mutated away, the His of ERBB3 for the Glu); give ``chain``
with them when the numbers are not unique.  ``positions``: one frame, (natoms, 3), in
place of the system's own.

### `class boonza.KinaseState(chain: 'str', lys: 'int', glu: 'int', hrd: 'int | None', dfg: 'int', hrd_motif: 'str', xdfg_motif: 'str', d1: 'float' = nan, d2: 'float' = nan, spatial: 'str | None' = None, dihedrals: 'tuple' = (nan, nan, nan, nan, nan, nan), chi1: 'float' = nan, rotamer: 'str | None' = None, cluster: 'str | None' = None, cluster_distance: 'float' = nan, nearest: 'str | None' = None, cb_distance: 'float' = nan, chelix: 'str | None' = None, salt_bridge: 'float' = nan, spine_his_phe: 'float' = nan, spine_phe_c: 'float' = nan, loop_hbond: 'float' = nan, notes: 'list' = <factory>) -> None`

What :func:`kinase_state` found for one kinase domain.

Residue numbers are the file's (``lys``, ``glu``, ``hrd``, the His or Tyr of the
HRD motif, None when the chain has no such motif, and ``dfg``, its Asp).  Distances
are in Å, angles in degrees; a value whose atoms are missing is NaN, and ``notes``
says what was missing or unusual.

### `boonza.area_derivative(sim, epsilon: 'float' = 0.001, molecules: 'bool | None' = None) -> 'float'`

dU/dA (kcal/mol/Å²) at constant volume, for the state of ``sim`` now (an OpenMM
Simulation or Context): how the potential energy changes as x and y stretch by
sqrt(1 + epsilon) and z shrinks by 1 / (1 + epsilon), what is in the box moved
with it.  Nothing is run; the state is put back as it was.

Its average over a run is the tension across the xy plane, whatever the force
field: a membrane's, or twice a liquid slab's, which has two faces, so
gamma = <dU/dA> / 2 (times :data:`MN_PER_M` for mN/m).  It is the pressure
tensor's Lz [Pzz - (Pxx + Pyy) / 2] by another road: the kinetic part of the
tensor is the same along x, y and z and drops out, and what is left is the
virial, which this is.  It needs saved frames rather than a pressure tensor,
which OpenMM does not report; one frame's value swings by tens of mN/m, so
the error of the mean goes as one over the square root of the frames.

``molecules``: move each molecule's centre of mass with the box and keep its
shape (the molecular virial, as OpenMM's barostats scale), rather than every
particle (the atomic virial).  The two give the same average, but a
constrained bond pays no energy for being stretched, so with constraints only
the molecular one is right: None chooses it when the system has constraints,
and False with constraints is an error.  A molecule moved whole keeps its
virtual sites on their parents; scaling particles moves them off, and they are
put back.

``epsilon``: at 1e-3 the difference is well above rounding in single and mixed
precision (about 0.05 mN/m a frame on a 10 nm Martini slab, against 0.3 at
1e-4), and the energy is still linear in it (0.1 mN/m off at 3e-3, 1.4% at
1e-2).

### `boonza.clusters(system, sel, positions=None, *, cutoff: 'float', minimum: 'int' = 2, weights=None)`

Every cluster of the molecules ``sel`` picks, largest first, and those in none:
a :class:`Clusters` for a frame, a list of them for frames.

Each molecule stands at the centre of its atoms in ``sel``, made whole across the
box -- ``"resname TO and name GL1 GL2 GL3"`` is a Martini triolein's glycerol,
``"resname TG and name G"`` a GrimeMadsen triglyceride's, ``"resname TO"`` with
``weights="mass"`` a triolein's centre of mass -- and two molecules are together
when those centres are within ``cutoff`` Å, across the box's edges too.
``weights``: as :func:`radius_of_gyration` takes them; None, the default, weighs
the atoms alike.
A cluster is everything joined that way that has ``minimum`` molecules at least;
what is left is ``unclustered``.  ``total``, and so every share, counts the
molecules ``sel`` picks.  ``sel`` is a selection, an AtomSel or atom indices, so
a frame's own choice (the molecules between a membrane's leaflets, say) is a list
of indices.  ``cutoff`` has no default: it is the model's.

``positions``: every frame of the system's trajectory when it was loaded with
one, else its own positions; or a trajectory, a Frames block or an (nframes,
natoms, 3) array, each frame with its box (the system's cell for an array); or
one Frame, or one (natoms, 3) array.  One frame gives its Clusters, frames a list.

    s = boonza.load("solvated.dms", "trajectory.dcd")
    each = boonza.clusters(s, "resname TO and name GL1 GL2 GL3", cutoff=12.0)
    [c.share() for c in each]         # the largest cluster's share, frame by frame
    found = each[-1]
    found[0].size, found[0].anisotropy, found.sizes, len(found.unclustered)

### `boonza.leaflet_depth(system, sel, positions=None, *, upper, lower, reach: 'float' = 20.0, weights=None)`

How deep each molecule ``sel`` picks sits in a membrane, frame by frame: 0 at
the lower leaflet's surface, 1 at the upper one's, 0.5 halfway between them.

Each molecule stands at the centre of its atoms in ``sel``, made whole across the
box, as in :func:`clusters`.  ``upper`` and ``lower`` pick the atoms that mark
the two surfaces -- a Martini phospholipid's phosphates, leaflet by leaflet:
``"chain UPPER and name PO4"`` -- and a surface's height at a molecule is the
mean of its atoms within ``reach`` Å of it in the plane of the membrane (xy),
across the box's edges, so a membrane that bends, or swells around a lens, is
followed.  Below 0 or above 1 is beyond a surface, in the water; NaN where a
surface has no atom within reach.

One frame gives an array, a depth for each molecule in residue order; frames a
(nframes, molecules) array.  ``positions`` and ``weights`` are as for
:func:`clusters`.

    glycerol = s.select("resname TO and name GL1 GL2 GL3").ids
    depth = boonza.leaflet_depth(s, glycerol, frame, upper="chain UPPER and name PO4",
                                 lower="chain LOWER and name PO4")
    between = (depth > 0.3) & (depth < 0.7)   # nearer the middle than a surface

### `class boonza.analysis.Clusters(found, unclustered, total: 'int')`

What :func:`clusters` finds: the clusters, largest first, and what is in none.

It is a sequence -- ``found[0]`` is the largest cluster, ``found[1]`` the second,
``len(found)`` how many there are -- of :class:`Cluster`.  ``sizes`` and ``shares``
are theirs in that order, ``unclustered`` the molecules (residue indices) that are
in no cluster, and ``total`` all the molecules clustered.

### `class boonza.analysis.Cluster(residues: 'np.ndarray', atoms: 'np.ndarray', xyz: 'np.ndarray', total: 'int', wraps: 'np.ndarray' = <factory>) -> None`

Molecules that are together: which, where, and what shape they make.

``residues`` are the molecules (residue indices of the system) and ``atoms`` their
beads, with ``xyz`` (Å) the beads' positions made whole, so that a cluster lying
across the edge of the box is in one piece.  ``total`` is how many molecules of
its kind the system has.  ``wraps`` says along which of the box's three vectors
the cluster reaches round to its own image -- an oil layer that spans a membrane's
box wraps x and y, a lens wraps nothing -- and so has no edge there; its ``xyz``
is then one turn of it unrolled, and its shape that turn's.

## RDKit

### `boonza.to_rdkit(system, atoms=None, sanitize: 'bool' = True, implicit_hydrogens: 'bool' = True, conformer: 'bool' = True, stereo: 'bool' = True, residue_info: 'bool' = True)`

RDKit molecule of ``atoms`` (indices, AtomSel, selection string; default all).

Bonds use the system's orders; bonds to pseudo particles are zero-order,
and bonds with a true ``aromatic`` property stay aromatic.  Like RDKit's
MOL reader, open valences are filled with implicit hydrogens; pass
``implicit_hydrogens=False`` to keep them as radicals.  With a conformer,
stereochemistry is assigned from 3D.  ct properties become molecule
properties.

### `boonza.from_rdkit(mol, conf_id: 'int' = -1, add_hydrogens: 'bool' = False, name: 'str | None' = None) -> 'System'`

System from an RDKit molecule; bonds are kekulized.

Implicit hydrogens are an error unless ``add_hydrogens`` (then they are
added, with coordinates when the molecule has a conformer).

### `boonza.fragments_to_rdkit(system, atoms=None, **kwargs) -> 'list'`

One RDKit molecule per molecule (fragment) touching ``atoms``.

### `boonza.assign_bond_orders(system, atoms=None, charge: 'int | None' = None, max_iterations: 'int' = 100000) -> 'None'`

Perceive bond orders and formal charges from connectivity and geometry, in place.

Uses RDKit's DetermineBondOrders (xyz2mol) on each molecule touching
``atoms``; hydrogens must be present.  The total charge of each molecule
is its current formal charge sum unless ``charge`` is given (only for a
single molecule).  Best suited to ligands and other small molecules.

The search tries arrangements of double bonds one after another, and on a
large molecule with many unsaturated atoms (a peptide) there are more than
can ever be tried: after ``max_iterations`` of them it is given up with a
:class:`BondOrderSearchError`, the system as it was (0: never given up).

## OpenMM

### `boonza.to_openmm(system, nonbonded_method: 'str' = 'NoCutoff', cutoff: 'float' = 9.0, constraints: 'bool' = True, dispersion_correction: 'bool' = True, ewald_tolerance: 'float' = 0.0005, epsilon_r: 'float' = 1.0, epsilon_rf: 'float | None' = None, lj_shift: 'bool' = False, lj_switch: 'str' = 'none', switch_distance: 'float | None' = None)`

(Topology, System, positions) for OpenMM; cutoff in Å.

``nonbonded_method`` is an OpenMM NonbondedForce method name (NoCutoff,
CutoffNonPeriodic, CutoffPeriodic, Ewald, PME, LJPME).  With
``constraints``, the constraint tables become OpenMM constraints and
stretch/angle terms marked ``constrained`` are left out.

The rest are GROMACS's settings, for coarse-grained force fields that were
made with them.  ``epsilon_r`` divides every Coulomb interaction.
``epsilon_rf`` is the reaction-field dielectric, 0 meaning infinity as in
GROMACS; with it, the energy is GROMACS's to the digit, including the terms
GROMACS adds for excluded pairs and for each charge with itself.
``lj_shift`` shifts every Lennard-Jones pair to zero at the cutoff.  Martini
uses all three: ``epsilon_r=15, epsilon_rf=0, lj_shift=True``, cutoff 11 Å,
and no dispersion correction.

``lj_switch`` brings Lennard-Jones to zero between ``switch_distance`` (Å)
and the cutoff: ``"force"`` is CHARMM's force switch (Steinbach & Brooks
1994, CHARMM's vfswitch and GROMACS's force-switch), which tapers the force
and so shifts the energy below the switch by a constant; ``"potential"`` is
OpenMM's own switch, which tapers the energy (OpenFF's).  A force switch
leaves nothing past the cutoff for a dispersion correction to stand for, so
the two together are refused.

### `boonza.from_openmm(topology, omm_system=None, positions=None, ignore_unknown: 'bool' = False) -> 'System'`

System from an OpenMM Topology and, optionally, System (positions in nm).

Without ``omm_system`` only the structure is converted, with masses from
the elements.  Forces become DMS tables: harmonic bonds (Urey-Bradley
terms included) and angles, periodic and Ryckaert-Bellemans torsions,
CMAP, Coulomb and Lennard-Jones with exceptions, and the custom forms
CHARMM, GROMACS and OpenMM's ForceField use: harmonic impropers,
position restraints, tabulated Lennard-Jones (NBFIX), per-particle
geometric Lennard-Jones and 12-6/Coulomb pair bonds.  Custom forces are
recognized by evaluating them on small test geometries, not by their
text.  ``ignore_unknown`` skips forces without a DMS equivalent instead
of raising.

### `boonza.openmm_energies(system, positions=None, platform: 'str' = 'Reference', **kwargs) -> 'dict'`

Energy of each translated force in kcal/mol (and the total).

### `boonza.omm.state(sim, system=None)`

(positions Å, cell Å) of an OpenMM simulation (or context) now; with ``system``,
put into it too.

### `boonza.md.warm_up(simulation, temperature: 'float', timesteps, steps: 'int' = 1000, *, tolerance: 'float' = 10.0, iterations: 'int' = 5000, seed: 'int' = 1, stage=None) -> 'None'`

Minimize, give velocities at ``temperature`` (K), and step up to the
integrator's own step through ``timesteps`` (ps), ``steps`` steps at each.

A large step straight from a minimum can blow up even where it is stable
afterwards: OpenMM's minimizer stops higher than GROMACS's, and the first steps
meet the strain it leaves.  So a coarse-grained system is walked up -- Martini
through 2, 5 and 10 fs to its 20 (``boonza.martini.WARM_UP``), a GrimeMadsen
system through a tenth and a third of its 50 (``boonza.grimemadsen.WARM_UP``).
A step in ``timesteps`` not below the integrator's own is skipped, and the
integrator is left at its own step.  It must have a step size to set (Langevin
middle, Verlet, ...).  ``tolerance`` (kJ/mol/nm) and ``iterations`` are the
minimizer's, ``seed`` the velocities'; ``stage`` is told "minimizing", then
"warming up".

## MM/GBSA

### `boonza.gbsa(system, positions=None, *, ligand='not (polymer or water or ions) and noh', receptor=None, keep: 'str | None' = None, model: 'str' = 'GBn2', salt: 'float' = 0.0, dielectric: 'float' = 78.5, surface_tension: 'float' = 0.0072, stride: 'int' = 1, platform: 'str | None' = None, box=None) -> 'GBSA'`

MM/GBSA binding energy of ``ligand`` in ``system``, over ``positions``.

``system`` is the run's structure, water and all: the solvent is dropped
(everything but water and ions is kept, or ``keep`` says what is -- a
structural ion, say), the ligand is ``ligand`` and the receptor is the
rest, or ``receptor``; both are selections or atom indices of ``system``,
and the ligand is kept whatever it is made of, a water molecule included.
``positions`` is a Trajectory, a Frames block, an (nframes, natoms, 3)
array of every atom, or None for the system's own coordinates; every
``stride``-th frame is scored.  Each frame is made whole and the ligand
imaged beside the receptor first, since a trajectory is written wrapped;
an array of positions is imaged in ``box`` (the system's cell by default;
all zeros for a structure whose cell is a crystal's and not a box).

``model`` is one of :data:`MODELS`, ``salt`` in mol/L, ``surface_tension``
in kcal/mol/A^2 over the buried solvent-accessible area, and ``platform``
an OpenMM platform (CPU when there is one).  A ligand bonded to the
receptor is refused: its bonded terms would not cancel, and a covalent
complex is not what MM/GBSA measures.

### `class boonza.GBSA(model: 'str', frames: 'np.ndarray', terms: 'dict[str, np.ndarray]' = <factory>, pieces: 'dict[str, dict[str, np.ndarray]]' = <factory>, areas: 'dict[str, np.ndarray]' = <factory>, natoms: 'dict[str, int]' = <factory>) -> None`

A run's binding energies, frame by frame, in kcal/mol.

``terms`` holds the differences, complex minus receptor minus ligand, by
name: ``vdw``, ``elec``, ``gb`` (polar solvation), ``sa`` (nonpolar, from
the buried surface), and ``bonded``, which is zero to the precision of the
arithmetic and is kept as the check that it is.  ``pieces`` holds the
energies the differences were taken from, and ``areas`` the solvent-
accessible surface (A^2) of each piece.

### `boonza.gb_force(system, topology=None, model: 'str' = 'GBn2', salt: 'float' = 0.0, dielectric: 'float' = 78.5, surface_area: 'str | None' = None)`

OpenMM's ``model`` over ``system``'s atoms, ready to add to its OpenMM System.

Charges come from the force-field tables.  Radii and screening come from
the elements and bonds as Amber assigns them (mbondi3 for GBn2, mbondi2
for the others), through OpenMM's own tables -- what OpenMM does for a
prmtop given ``implicitSolvent=`` -- so a ligand's atoms are treated as
the protein's are, by what they are bonded to rather than by residue
name.  ``topology`` is the OpenMM Topology ``to_openmm`` returned, and is
built when not given.  ``surface_area``: None, or ``"ACE"`` for OpenMM's
analytical nonpolar term, what it simulates with; a binding energy takes
its nonpolar term from the buried surface instead.

## CTMD

### `boonza.ctmd.run(system, workdir, reference=None, *, settings: 'Settings | None' = None, forcefields=None, platform: 'str | None' = None, log=<built-in function print>)`

CTMD on one pose: the unbiased filter, then the biased replicas.

``system`` is the prepared, equilibrated complex (what ``boonza md`` leaves as
``equilibrated.dms``) and ``reference`` the structure the pose is measured
against, which is the docked pose itself: the published protocol measures drift
from the pose docking gave, not from where the unbiased run ended, so that the
drift counts against the ligand.  Without one, ``system``'s own coordinates are
the reference.

The filter run is unbiased: a ligand that leaves the site there is scored 0 and
no replica is run for it.  Each replica then deposits bias along the drmsd until
its time is up or the ligand is gone (see :class:`Settings`), and writes a
``colvar_K.dat`` beside a ``bias_K.npy``.  Returns what
:func:`boonza.ctmd.score.score_run` makes of them.

### `class boonza.ctmd.Settings(sigma: 'float' = 0.015, height: 'float' = 1.75, bias_factor: 'float' = 10.0, pace: 'float' = 1.0, grid: 'tuple[float, float]' = (0.0, 1.5), bins: 'int' = 200, temperature: 'float' = 303.0, timestep: 'float' = 0.002, replicas: 'int' = 3, nanoseconds: 'float' = 5.0, filter_nanoseconds: 'float' = 5.0, stride: 'float' = 0.2, cutoff: 'float' = 0.6, commit: 'float' = 200.0, seed: 'int' = 0, friction: 'float' = 1.0, pressure: 'float | None' = 1.0, cv: 'dict' = <factory>) -> None`

How a CTMD run is biased and how long it goes on for.

The published values, with the coordinate's width ``sigma``, its range
``grid`` and the escape ``cutoff`` in nm, ``height`` in kJ/mol and the times in
ps.  ``commit`` is how long the ligand must stay past ``cutoff`` to count as
gone, which stops the replica.

### `class boonza.ctmd.Pose(name: 'str', score: 'float', error: 'float' = 0.0, exit_time: 'float' = 0.0, replicas: 'list[Replica]' = <factory>, filtered: 'bool' = False) -> None`

What CTMD makes of one pose: its score, and the replicas behind it.

### `class boonza.ctmd.Replica(index: 'int', time: 'np.ndarray', drmsd: 'np.ndarray', work: 'np.ndarray', escaped_at: 'float | None', score: 'float') -> None`

One biased trajectory: the coordinate, the work, and where it ended.

### `boonza.ctmd.reversible_work(bias, bias_factor: 'float', temperature: 'float') -> 'float'`

c(t) in kJ/mol from a well-tempered bias grid (kJ/mol).

The grid's spacing cancels in the ratio, so only the values matter; the sums are
taken through their logs, since the exponents reach thousands at a bias of a few
kJ/mol.  A flat bias gives back its own value, and no bias gives 0.

### `boonza.ctmd.bias_grid(meta, bias_factor: 'float') -> 'np.ndarray'`

The bias V(s,t) in kJ/mol, from what ``Metadynamics`` reports as free energy.

``getFreeEnergy`` returns ``-gamma/(gamma - 1) * V``, so this undoes that rather
than reaching into the object.

### `boonza.ctmd.drmsd_force(system, reference=None, *, ligand: 'str | None' = None, pocket: 'str' = 'protein and name CA', cutoff: 'float' = 8.0, periodic: 'bool' = True, index=None)`

An OpenMM force whose energy is the pocket-ligand drmsd in nm.

``sqrt(mean((d - d_ref)^2))`` over the pairs of :func:`drmsd_pairs`: a
``CustomBondForce`` sums the squares, and a ``CustomCVForce`` takes the root.  It
is 0 at the reference and grows as the ligand leaves, and needs no superposition,
so the protein is free to move while it is biased.

``index``: where each atom of ``system`` sits in the OpenMM system the force goes
into, for a structure the force field reordered (``parameterize`` leaves that map
in its ``view_index`` column).  Without it the two are taken to agree.

Returns ``(force, npairs)``.

### `boonza.ctmd.drmsd_pairs(system, reference=None, ligand: 'str | None' = None, pocket: 'str' = 'protein and name CA', cutoff: 'float' = 8.0, periodic: 'bool' = True)`

The pairs the coordinate is built from: ``(pocket atoms, ligand atoms, distances)``.

``reference`` is the structure the pose is measured against (default: ``system``
itself, so the coordinate starts at 0).  The distances are the reference's, in nm,
as an (npocket, nligand) array.  Atoms are paired by index, so ``reference`` must
be the same system -- a frame of it, or the structure it was built from.

### `boonza.ctmd.drmsd_of(system, positions=None, **kwargs) -> 'float'`

The coordinate's value (nm) at ``positions``, without running anything.

For a sanity check against :func:`boonza.drmsd`, and to see where a pose starts.

### `boonza.ctmd.score_pose(folder, name: 'str | None' = None, *, replicas: 'int' = 3, cutoff: 'float' = 0.6, commit: 'float' = 200.0, bootstrap: 'int' = 250, until: 'float | None' = None, seed: 'int' = 0) -> 'Pose'`

One pose's score, from the COLVAR files in ``folder``.

With exactly ``replicas`` usable trajectories the score is their lowest.  With
more, ``bootstrap`` draws of ``replicas`` are taken and their lowest scores
averaged, as the published analysis does; the spread of those draws is the error.
A folder with a ``filter.dat`` whose coordinate ends past ``cutoff`` is a ligand
that left unbiased, and scores 0.

### `boonza.ctmd.read_replicas(folder, cutoff: 'float' = 0.6, commit: 'float' = 200.0, until: 'float | None' = None) -> 'list[Replica]'`

Every ``colvar_K.dat`` or ``COLVAR_K`` of ``folder``, scored.

``until``: read only this many ps of each, to ask what a shorter run would have
said.

### `boonza.ctmd.replica_score(time, drmsd, work, cutoff: 'float' = 0.6, commit: 'float' = 200.0)`

``(score, escaped_at)``: c(t) where the ligand left, or at the end of the run.

### `boonza.ctmd.rank(poses) -> 'list[Pose]'`

The poses, best first: by score, then by how long the ligand lasted.

### `boonza.ctmd.enrichment_factor(hits, scores, fraction: 'float' = 0.3) -> 'float'`

How many more hits the top ``fraction`` holds than chance would give.

``hits`` is 1 for a binder and 0 for a non-binder, ``scores`` is what ranks them
(higher first).  1.0 is chance.

### `boonza.ctmd.bedroc(hits, scores, alpha: 'float' = 20.0) -> 'float'`

BEDROC (Truchon and Bayly 2007): the ROC area with the top weighted.

``alpha`` says how steeply: 20, the usual choice, puts about 80% of the weight in
the first 8%.  1.0 is a perfect ranking, 0.0 the reverse of one.

## Drawing molecules

### `boonza.draw(smiles, path, names=None, size=(300, 250), columns: 'int' = 4, rows: 'int | None' = None, highlight: 'str | None' = None, mcs: 'bool' = False, align: 'bool' = False, labels: 'bool' = True) -> 'Drawing'`

Draw ``smiles`` into ``path`` (.png or .svg); returns a :class:`Drawing`.

One molecule fills the picture; several are laid out ``columns`` wide,
each ``size`` pixels, labelled with their names (or their SMILES, when
the list carries none) unless ``labels`` is off.  ``rows`` caps the grid,
and anything beyond one page goes to ``out-2.png``, ``out-3.png`` and so
on, so a library does not become one unreadable image.

``highlight`` is a SMARTS marked wherever it is found.  ``mcs`` finds the
largest scaffold the molecules share and marks that instead, which is the
version to reach for when you do not already know what they have in
common.  ``align`` lays them out so that the marked core sits the same way
up in every picture, which is what makes a series comparable by eye.

### `class boonza.Drawing(files: 'list' = <factory>, failures: 'list' = <factory>, core: 'str | None' = None, aligned: 'int' = 0, drawn: 'int' = 0) -> None`

What a call to :func:`draw` produced.

``files`` are the pictures written (more than one when ``rows`` caps the
grid), ``failures`` the SMILES RDKit could not read, ``core`` the SMARTS
that was marked, and ``aligned`` how many molecules were laid out on it.
``core`` is None when ``--mcs`` found nothing the molecules share, which
is worth saying: the picture is then simply unmarked.

### `boonza.common_core(mols, timeout: 'int' = 20)`

The maximum common substructure of ``mols``, or None if there is none.

Bonds match on order and atoms on element, which is what makes the result
a scaffold a chemist would recognize rather than a shape that happens to
overlap.  Needs two molecules; one molecule is its own core.

### `boonza.read_smiles(text: 'str') -> 'list[tuple[str, str]]'`

``(smiles, name)`` per non-empty line, as a ``.smi`` file holds them.

A line is a SMILES and, after a space or a tab, an optional name, which
may hold spaces and may be quoted; a line that starts with ``#`` is a
comment (a ``#`` further along is a triple bond, or part of the name).
The name is what a grid labels the molecule with, so a file that carries
names needs nothing else to make a legible picture.

## Backmapping

### `boonza.backmap(cg, reference=None, positions=None, *, model: 'str' = 'auto', **options)`

The all-atom structure of a coarse-grained frame.

``cg`` is the coarse-grained system and ``positions`` its beads' positions for
the frame wanted (default: its own); ``reference`` the all-atom structure the
run was built from, where the model can use one.  ``model``: ``sirah``,
``martini``, or ``auto`` to read it from the bead names
(:func:`detect_model`).  The other ``options`` are the model's own:
:func:`boonza.sirah.backmap` for SIRAH.  Martini is not turned back yet.

### `boonza.detect_model(cg) -> 'str | None'`

Which model ``cg``'s beads are: ``sirah`` (its backbone beads GN, GC, GO, or a
nucleotide's PX), ``martini`` (a BB bead), or None when it is neither.

## Martini

### `boonza.martinize(system, atoms: 'str' = 'protein', *, ss: 'str | None' = None, trust_connectivity: 'bool' = False, elastic: 'bool' = False, elastic_selection: 'str | None' = None, elastic_fc: 'float' = 700.0, elastic_lower: 'float' = 0.0, elastic_upper: 'float' = 9.0, elastic_decay: 'float' = 0.0, elastic_power: 'float' = 0.0, elastic_min_fc: 'float' = 0.0, res_min_dist: 'int | None' = None, cys: 'str | float' = 'auto', neutral_termini: 'bool' = False, scfix: 'bool' = True, extdih: 'bool' = False, forcefield: 'str' = 'martini3001', cofactors: 'bool' = False, cofactor_fc: 'float' = 700.0, cofactor_neighbours=None, cofactor_tethers=None, cofactor_reach: 'float' = 12.0, cofactor_anchors: 'bool' = True, cofactor_side_chains: 'bool' = False, go=None, go_eps: 'float' = 9.414, go_low: 'float' = 0.3, go_up: 'float' = 1.1, go_res_dist: 'int' = 3) -> 'Martinized'`

Martini beads and topology for the proteins of ``system``, as martinize2 makes them.

``forcefield`` is the version: ``"martini3001"`` or ``"martini22"``, each
read from vermouth's own files for it.  Martini 2.2 leans on secondary
structure where Martini 3 does not, names its residues as CHARMM does
(``HSD`` and not ``HIS``, which boonza renames to), and cuts a tryptophan's
rings and reads a phenylalanine's along other lines, so it maps a residue
onto beads by its own rules.

``cofactors`` maps what the force field has no residue for -- a structural
zinc, an ADP, a heme -- as inert beads rather than refusing it: one uncharged
apolar bead per heavy atom, every pair inside it excluded, its shape held by
bands and the whole thing banded to whatever protein beads lie within
:data:`COORDINATION` of it (``cofactor_fc`` kJ/mol/nm², as the elastic
network's).  It is there to hold the room up, so that probes cannot enter
space the cofactor occupies, and to say nothing else: no charge and no
chemistry are invented, and nothing can distort the fold, which the bands and
the elastic network hold.  That is honest only while the cofactor is buried,
where nothing can reach it to read its chemistry wrongly, so one that is not
is warned about rather than quietly approximated.  A cofactor with parameters
of its own deserves them instead: include its ``.itp`` and leave it out of
``atoms``.

``ss``: secondary structure, one DSSP code per residue of ``atoms``; by
default boonza's DSSP is run on the structure, and ``ss=False`` leaves it
unassigned (the backbone then takes the coil terms, as martinize2's
links give a residue with no secondary structure).  ``elastic`` adds
martinize2's elastic network between backbone beads ``elastic_lower`` to
``elastic_upper`` Å apart (``-el``/``-eu``), over every molecule or only
the residues ``elastic_selection`` picks -- a receptor held rigid while a
peptide bound to it stays free, say; a band never joins two molecules
either way, since a molecule's bonds are its own, with force constant
``elastic_fc`` kJ/mol/nm² (``-ef``), decay ``elastic_decay`` and
``elastic_power`` (``-ea``/``-ep``), dropping those below
``elastic_min_fc`` (``-em``) and those within ``res_min_dist`` residues
apart in the residue graph (default 2, as martinize2's).  ``cys``: ``"auto"``
bonds cysteines whose sulfurs are bonded, ``"none"`` never, or a
distance in Å.  ``neutral_termini`` makes neutral termini;
``scfix``/``extdih`` as martinize2's (side-chain corrections on by
default).  Hydrogens present in the structure decide protonation:
Asp/Glu with a carboxyl hydrogen and Lys with two amine hydrogens are
neutral, and His is typed by which ring nitrogens carry one.  A capping
group at a chain end (ACE, NME) is left out, and the end it capped made
neutral, as the cap had it.

``go`` holds the fold with native contacts instead of an elastic network:
a GoMartini model, from the 18-column RCSU contact map it names (a path, or
the contacts :func:`boonza.martini.go.read_contact_map` reads from one).
Every pair of residues the map holds both ways, more than ``go_res_dist``
residues apart along the chain and between ``go_low`` and ``go_up`` nm
apart, gets a Lennard-Jones well ``go_eps`` kJ/mol deep at the distance it
is already at, between virtual sites of their backbone beads
(martinize2's ``-go``, ``-go-eps``, ``-go-low``, ``-go-up``,
``-go-res-dist``).  A well is a minimum rather than a constraint, so a
contact can break and come back where a rubber band cannot; it is what the
network would otherwise be and not something to add to it.

### `class boonza.Martinized(molecules: 'list', positions: 'np.ndarray', cell: 'np.ndarray | None', names: 'list' = <factory>, ss: 'str' = '', solvent: 'list' = <factory>, copies: 'list' = <factory>, lipids: 'list' = <factory>, lipid_layers: 'list' = <factory>, includes: 'list' = <factory>, martini: 'int' = 3, go: 'object | None' = None, membrane: 'dict' = <factory>) -> None`

The Martini beads of a system and their GROMACS topology.

``molecules`` holds one topology per molecule (chains joined by a
disulfide are one molecule), ``solvent`` the (name, count) of water and
ion beads after them (see :func:`boonza.martini.solvate`), ``positions``
every bead in Å, ``cell`` the box.  ``itp``/``top`` give GROMACS text;
``save`` writes the files; ``system`` loads them into a boonza System for
OpenMM.

### `boonza.martini.contact_map(system, atoms: 'str' = 'protein') -> 'ContactMap'`

The RCSU/OV contact map of an all-atom structure.

``atoms`` is what to read it over, as a selection; every chain is read
together, so a contact between two of them counts as the structure shows
it.  The residue numbers and chains are the structure's own, which is what
a Go model keys its wells by.

An atom with no coordinates takes no part, and neither does one whose
residue the tables do not hold -- a cofactor, a ligand, a water -- though
such an atom still takes up room: it can win a point of another atom's
sphere and so keep it from touching a third.

### `boonza.martini.parameters(*names) -> list[pathlib.Path]`

Parameter files that came with boonza, by name; all of them with none.

The Martini 3.0.0 release from cgmartini.nl and the Martini 3 lipidome
(``LIPIDS``), unchanged, so that martinizing and building a membrane need
no separate download, and the Martini 2 files
for what has not been ported to Martini 3.  The two must not be mixed in
one system.  Give a path of your own instead wherever one of these is
taken, to use another version or a lipid boonza does not carry.

### `boonza.martini.solvate(m: 'Martinized', padding: 'float' = 10.0, box=None, salt: 'float' = 0.15, neutralize: 'bool' = True, clash: 'float' = 4.2, ion_distance: 'float' = 5.0, seed: 'int' = 0) -> 'Martinized'`

``m`` in a box of Martini water (W beads, 4 waters each), with Na+/Cl- ions.

The water and ions are written for whichever Martini ``m`` is: Martini 3
gets the ``solvent.itp`` boonza writes, Martini 2 its own upstream
definitions (``P4`` water, ``Qd``/``Qa`` ions).  The box of water tiled in
was equilibrated under Martini 3; Martini 2's water is close enough in
density to start from it, and equilibration settles the difference.

``box``: edge lengths (one value or three, Å); by default a cube of the
proteins' largest extent plus ``padding`` on each side.  The proteins are
centered, and a box of water equilibrated at 300 K and 1 bar is tiled
around them; water beads within ``clash`` Å of a protein bead are
removed, and one of each pair closer than 3.5 Å where the tiles meet the
box's faces.  Counterions
neutralize the proteins (``neutralize``), then ion pairs bring the salt
to ``salt`` mol/L, counted against the waters as boonza's all-atom
``neutralize`` counts them.  Ions replace water beads at least
``ion_distance`` Å from the proteins, picked in an order fixed by
``seed``.

### `boonza.martini.bilayer(lipid_itps, upper: 'dict', lower: 'dict | None' = None, size=None, area_per_lipid: 'float' = 60.0, water: 'float' = 25.0, salt: 'float' = 0.15, protein: 'Martinized | None' = None, protein_origin: 'bool' = False, protein_shift: 'float' = 0.0, martini: 'int' = 3, lipid_clash: 'float | None' = None, seed: 'int' = 0, copies: 'int' = 1, protein_distance: 'float | None' = None, between: 'dict | None' = None, separation: 'float' = 0.0, overlap: 'str' = 'shift', numbers: 'bool' = False, bound: 'dict | None' = None) -> 'Martinized'`

A Martini lipid bilayer in water, optionally around proteins, as insane builds one.

``upper``/``lower``: lipid name -> share in each leaflet (``lower`` is
``upper`` by default), for molecule types in ``lipid_itps`` (Martini's
lipid and sterol topologies).  The membrane is ``size`` Å square (or
(x, y)) with lipids on the lattice nearest ``area_per_lipid`` Å² per
lipid, lies in the xy plane with its midplane at the box's center, and
has ``water`` Å of water beyond its lipids on each side (and beyond the
protein).  Each lipid is a straight template from its topology, turned
about its axis the way, of 12 tried at random, that keeps it farthest
from the lipids already around it.

``protein``: a martinized system (from :func:`boonza.martinize`),
oriented with the membrane normal along z.  Its center goes to the
middle of the box; along z, its center goes to the midplane, or with
``protein_origin`` its z = 0 does (as OPM orients structures), then it
moves by ``protein_shift`` Å.  No lipid is put with a bead within
``lipid_clash`` Å of a protein bead (3 by default, beads being soft and
the first minimization parting them; 4.5 with ``overlap="remove"``), and
the lipids of a leaflet keep the shares asked for, so a protein that
takes more of one leaflet than of the other leaves that leaflet fewer
lipids of the same composition.  The result's ``membrane`` says what was
built: each leaflet's lipids, the area the protein covers in it
(``protein_area``), the leaflet's own (``total_area``, the box's), what
is left to the lipids (``lipid_area``) and that for each of them
(``area_per_lipid``), in Å².
Water and ions are then added as :func:`boonza.martini.solvate` adds them.

``copies`` of the protein go on a grid, as square as their number allows,
with ``protein_distance`` Å (30 by default) at least between one copy and
the next -- and between a copy and its own periodic image, which is what
the distance means for a single protein.  A copy's width is that of the
circle around it, so the distance holds however the copies turn.  Without
``size`` the membrane is as large as the copies need (100 Å at least); a
``size`` too small for them is an error.  For one protein the distance is
asked for only when ``protein_distance`` is given.

``overlap``: what becomes of a lipid that would touch the protein.
``"shift"`` (the default) moves it aside, as mstool's builder does.  Each
leaflet holds what the area the protein leaves it holds -- the box's, less
the protein's footprint in that leaflet, over the lattice's area a lipid --
so a protein wider on one side leaves that leaflet fewer lipids, by its
area and no more.  The lipids on sites clear of the protein stay on them;
the ones the protein left no site go, one at a time, where there is most
room, which is the ring around the protein that sites a lipid apart could
not use, as near it as ``lipid_clash``.  ``"remove"`` leaves those out and
moves nothing, as insane does and as a vesicle or a tube always does:
fewer lipids, by that ring, and a gap around the protein for the run to
close.

``numbers``: ``upper`` and ``lower`` are then how many of each lipid a
leaflet has, not shares, and ``size`` is left out: the box is the square
that the larger leaflet covers, its lipids at ``area_per_lipid`` and the
protein's footprint beside them, so the other leaflet, given fewer than
that holds, starts with room to spare.  Every lipid asked for is placed,
on the lattice and, past its sites, where there is most room.

``between`` makes it a trilayer, the model of a lipid droplet's surface: the
two leaflets ``separation`` Å apart, and the space between them filled with
the molecules named, by share -- ``between={"TO": 1}, separation=60.0`` for
six nanometers of triolein under two monolayers.  As many molecules go in as
that volume holds (counted from their beads, so roughly: let the pressure
settle it), in layers on lattices, straight as the lipids are; a run melts
them.  z = 0 is still the middle of it all, so a protein meant for one
monolayer is put there with ``protein_shift`` or by its own coordinates.

``bound``: lipids that are already where they belong -- one in the protein's
binding site, say -- as {lipid name: [beads, ...]}, each an array of that
lipid's beads (Å, in its topology's order) in the coordinates ``protein`` has.
They go where the protein goes, keep their places, and are a lipid like any
other in the topology and in the run: nothing holds them.  The membrane's own
lipids and the water are put around them as around the protein, whose area in
a leaflet they add to.

``martini``: which Martini the lipid topologies are, 3 or 2.  It picks
the water and ions written beside them and the parameter file the
topology includes; it does not change how the bilayer is built, which
reads every bead and bond from ``lipid_itps``.

### `boonza.martini.vesicle(lipid_itps, outer: 'dict', inner: 'dict | None' = None, radius: 'float' = 80.0, area_per_lipid: 'float' = 60.0, water: 'float' = 25.0, salt: 'float' = 0.15, protein: 'Martinized | None' = None, protein_origin: 'bool' = False, protein_shift: 'float' = 0.0, martini: 'int' = 3, lipid_clash: 'float' = 4.5, seed: 'int' = 0, copies: 'int' = 1, protein_distance: 'float | None' = None, spacing: 'float | None' = None) -> 'Martinized'`

A Martini vesicle in a cube of water: a bilayer closed on itself.

``radius`` (Å) is that of the midsurface, where the two leaflets meet.
``outer``/``inner`` are the leaflets' lipids, as :func:`bilayer`'s
``upper``/``lower``.  A leaflet's lipids are spread evenly over the
sphere, as many as ``area_per_lipid`` allows on the surface through the
middle of that leaflet -- so the outer leaflet holds more lipids than the
inner one, by more the smaller the vesicle.  ``spacing`` Å is how far apart the
two middles are (the lipids' length by default): more of it gives the outer
leaflet more lipids and the inner fewer.  Water fills the cube,
``water`` Å beyond the vesicle on every side, and the vesicle's inside.

``protein``: as for :func:`bilayer`, with its z the membrane normal and
+z the outside.  One copy sits at the vesicle's +z pole; ``copies`` are
spread evenly over the sphere, each turned so that its own z points
outward, and ``protein_distance`` Å (30 by default) at least are kept
between the circles around them.

The numbers inside a vesicle are fixed once it is closed: neither water
nor lipids cross the membrane in a simulation of ordinary length, so the
lipids of the two leaflets and the water enclosed stay what was built.

### `boonza.martini.tube(lipid_itps, outer: 'dict', inner: 'dict | None' = None, radius: 'float' = 50.0, length: 'float' = 100.0, area_per_lipid: 'float' = 60.0, water: 'float' = 25.0, salt: 'float' = 0.15, protein: 'Martinized | None' = None, protein_origin: 'bool' = False, protein_shift: 'float' = 0.0, martini: 'int' = 3, lipid_clash: 'float' = 4.5, seed: 'int' = 0, copies: 'int' = 1, protein_distance: 'float | None' = None, spacing: 'float | None' = None) -> 'Martinized'`

A Martini membrane tube: a bilayer rolled into a cylinder along z.

``radius`` (Å) is that of the midsurface and ``length`` the box's z, which
the tube spans, so it is endless through the periodic boundary.
``outer``/``inner`` and the count of lipids in each leaflet are as for
:func:`vesicle`: ``area_per_lipid`` on the surface through the middle of
the leaflet, the middles ``spacing`` Å apart.  Water fills the inside of the
tube and the box around it, ``water`` Å beyond the lipids in x and y.

``protein``: as for :func:`bilayer`, with its z the membrane normal, +z
the outside and its x along the tube.  ``copies`` wind around the tube,
evenly along it and a golden angle apart around it, at least
``protein_distance`` Å (30 by default) between the circles around them;
for one protein that is asked of its periodic images along the tube, and
only when ``protein_distance`` is given.

### `boonza.martini.membrane(lipid_itps, shape: 'str', upper: 'dict', lower: 'dict | None' = None, *, size=None, numbers: 'bool' = False, between: 'dict | None' = None, separation: 'float' = 60.0, radius: 'float' = 80.0, length: 'float' = 100.0, **common) -> 'Martinized'`

A membrane of ``shape`` (:data:`SHAPES`): what ``boonza md`` and the viewer's
Membrane Builder both build with, so that one cannot be asked for what the other
cannot.  ``upper``/``lower`` are the outer and inner leaflets of a curved one;
``size`` and ``numbers`` are a flat membrane's, ``between``/``separation`` a
trilayer's, ``radius`` a vesicle's and a tube's and ``length`` a tube's.  The
rest goes to :func:`bilayer`, :func:`vesicle` or :func:`tube` as it is.  Å.

### `boonza.martini.lipid_templates(itps, names=None) -> 'dict[str, Lipid]'`

Templates for the molecule types in ``itps`` (Martini lipid topologies).

A template is built from the molecule's graph (its bonds, constraints and
virtual-site parents), as insane builds lipids: bead levels 3.3 Å apart
down from the first bead (the head), chains zig-zagging so that bonded
beads stay about a bond apart, branches (a phospholipid's two tails)
side by side.  Constraints are then brought to their lengths, virtual
sites put where their parents place them, and the molecule turned so its
long axis is along z, head up.  Minimization does the rest.

### `boonza.probe_contacts(system, runs, probes, cutoff: 'float' = 6.0, stride: 'int' = 1, periodic: 'bool' = True) -> 'ProbeMap'`

How often each residue of ``system`` touches each of ``probes``.

``runs`` is one trajectory or several (each with its own system, as
:func:`boonza.sites` takes them); ``probes`` are the residue names the
probes carry (``EK``, ``LL``, ...).  A residue and a probe touch in a
frame when any of their beads are within ``cutoff`` Å, minimum image if
``periodic``.  Runs that hold different probes pool: each column counts
only the frames of the runs that carried that probe.

### `class boonza.ProbeMap(residues: 'list', probes: 'list', contacts: 'np.ndarray', frames: 'int') -> None`

Contacts as a fraction of frames, residues down and probes across.

## GrimeMadsen lipids

### `boonza.grimemadsen.bilayer(upper: 'dict', lower: 'dict | None' = None, size=None, area_per_lipid: 'float' = 64.0, height: 'float | None' = None, model: 'str | Model | None' = None, temperature: 'float' = 310.0, angle: 'float | dict | None' = None, seed: 'int' = 0, protein: 'Protein | None' = None, clearance: 'float' = 6.0, between: 'dict | None' = None, separation: 'float' = 0.0, numbers: 'bool' = False) -> 'System'`

A flat bilayer in the xy plane of a box with nothing else in it.

``upper``/``lower``: molecule name -> share in each leaflet (``lower`` is
``upper`` by default); ``TG`` may be one of them, and starts among the lipids as
one of them.  The membrane is ``size`` Å square (or (x, y); 100 by default), with
the lipids of a leaflet on the lattice nearest ``area_per_lipid`` Å² each, and the box is
``height`` Å tall (the membrane's thickness and 100 Å by default: the model has
no water, so the height only has to keep the membrane from its own image).

``protein`` (:func:`seipin`, or a :class:`Protein` of one's own) is put at the
middle of the membrane, its -z side below, in place of every lipid that has a bead
within ``clearance`` Å of one of its beads.

``numbers``: ``upper`` and ``lower`` are then how many of each molecule a leaflet
has, not shares, and ``size`` is left out, as for :func:`boonza.martini.bilayer`:
the box is the square that the larger leaflet covers at ``area_per_lipid``, on a
lattice of at least that many sites, and the smaller leaflet starts with room to
spare.  ``gm.bilayer({"PL": 980, "TG": 20}, numbers=True)`` is a thousand a leaflet.

``between`` makes it a trilayer, the model of a lipid droplet's surface, as for
:func:`boonza.martini.bilayer`: the two leaflets ``separation`` Å apart and the
space between them filled with the molecules named, by share, as many as that
volume holds at :data:`BEAD_VOLUME` a bead -- ``between={"TG": 1}, separation=80.0``
for 8 nm of triolein.  The box grows by ``separation``.

### `boonza.grimemadsen.vesicle(outer: 'dict', inner: 'dict | None' = None, radius: 'float' = 200.0, area_per_lipid: 'float' = 64.0, spacing: 'float | None' = None, padding: 'float' = 100.0, model: 'str | Model | None' = None, temperature: 'float' = 310.0, angle: 'float | dict | None' = None, seed: 'int' = 0, protein: 'Protein | None' = None, clearance: 'float' = 6.0) -> 'System'`

A vesicle, a bilayer closed on itself, at the centre of a cubic box.

``radius`` (Å) is the midsurface's, where the leaflets meet.  Each leaflet has as
many lipids as ``area_per_lipid`` allows on the sphere through its middle, so the
outer one holds more; the two middles are ``spacing`` Å apart (:data:`SPACING` by
default), so more of it gives the outer leaflet more lipids and the inner fewer.
``padding`` Å of nothing are left around the vesicle.

``protein`` is put at the top of the vesicle, its axis through the centre and its
-z side inside, where the ring it crosses the membrane at (``protein.radius``)
is on the midsurface, in place of every lipid with a bead within ``clearance`` Å.

### `boonza.grimemadsen.tube(outer: 'dict', inner: 'dict | None' = None, radius: 'float' = 150.0, length: 'float' = 200.0, area_per_lipid: 'float' = 64.0, spacing: 'float | None' = None, padding: 'float' = 100.0, model: 'str | Model | None' = None, temperature: 'float' = 310.0, angle: 'float | dict | None' = None, seed: 'int' = 0) -> 'System'`

A membrane tube, a bilayer rolled about z and joined to itself across the box.

``radius`` (Å) is that of the bilayer's midsurface and ``length`` that of the box
along z.  As in :func:`vesicle`, each leaflet is given the lipids that cover it at
``area_per_lipid`` where its own middle is, half of ``spacing`` Å from the
midsurface, so the outer one holds more.  ``padding`` Å of nothing are left
around the tube.  Run
it with ``coupling="axial"``, which lets the length find where the tube is free of
stress along its axis.

### `boonza.grimemadsen.membrane(shape: 'str', upper: 'dict', lower: 'dict | None' = None, *, size=None, numbers: 'bool' = False, between: 'dict | None' = None, separation: 'float' = 60.0, radius: 'float' = 200.0, length: 'float' = 200.0, **common) -> 'System'`

A membrane of ``shape`` (``bilayer``, ``trilayer``, ``vesicle`` or ``tube``), as
:func:`boonza.martini.membrane` builds one, with the same arguments: ``upper``/``lower``
are the outer and inner leaflets of a curved one; ``size`` and ``numbers`` are a flat
membrane's, ``between``/``separation`` a trilayer's, ``radius`` a vesicle's and a
tube's and ``length`` a tube's.  The rest goes to :func:`bilayer`, :func:`vesicle` or
:func:`tube` as it is.  Å.

### `boonza.grimemadsen.bulk(numbers: 'dict', model: 'str | Model | None' = None, temperature: 'float' = 310.0, angle: 'float | dict | None' = None, seed: 'int' = 0) -> 'System'`

A periodic box of molecules and nothing else: ``numbers`` of each, name -> count.

They start on a lattice, a bead apart sideways and end to end, in a box as near a
cube as the count allows, each pointing up or down at random; a constant-pressure
run then finds the liquid's own density.

### `boonza.grimemadsen.build(molecules, cell=None, model: 'str | Model | None' = None, temperature: 'float' = 310.0, angle: 'float | dict | None' = None, proteins=()) -> 'System'`

A system of the model's molecules with its force field: ``molecules`` are
(name, coordinates) pairs, a molecule's beads from the head down, in Å.

``temperature`` (K) is what the parameters, which are in kT, are turned into
kcal/mol at, and so the temperature to run at.  ``angle`` replaces the strength
of a phospholipid's angles (kT/rad²) -- the model's one knob, which sets how stiff
the membrane is -- for all of them or, as a dict, by name.  ``proteins`` are
(:class:`Protein`, coordinates) pairs, each after the lipids and in chains of its
own; the set is given their beads' types.

### `boonza.grimemadsen.simulation(system: 'System', temperature: 'float' = 310.0, timestep: 'float' = 0.05, friction: 'float' = 0.01, coupling: 'str | None' = None, pressure: 'float' = 0.0, tension: 'float' = 0.0, barostat_every: 'int' = 25, platform: 'str | None' = None, seed: 'int' = 0)`

An OpenMM Simulation of a GrimeMadsen lipid system: Langevin dynamics at ``temperature`` (K)
with a ``timestep`` of 50 fs and a thermostat time of 100 ps, as the model is run.

``coupling``: None keeps the box (the way to run a vesicle, or a flat membrane at
a chosen area); ``"membrane"`` lets x and y change together against ``tension``
(bar nm; 0 is a membrane free of tension) with z fixed, since there is nothing
above the membrane to press on it; ``"isotropic"`` scales the whole box against
``pressure`` (bar), for a bulk liquid; ``"axial"`` lets z alone change against
``pressure``, for a tube along z (0: free of stress along its axis).

### `boonza.grimemadsen.temperature_of(system: 'System') -> 'float'`

The temperature (K) a GrimeMadsen system's parameters were turned into kcal/mol
at, which is the one temperature to run it at: the model is set in kT, so the same
numbers at another temperature are another model.

:func:`build` records it in the system (a DMS file keeps it).  A system written
before it did is read from its parameters instead: the lipids' bonds are
``Model.bond`` (25 kT/Å² in both sets) and a tail bead meets a tail bead with
a = 50 kT/Å (``wen2025``) or 25 kT/Å (``kim2022``), and the two have to give the
same temperature.  A system they do not account for -- other bonds, another
tail -- is an error, rather than a guess.

### `boonza.grimemadsen.model_for(names, model: 'str | None' = None) -> 'str'`

The set the molecules ``names`` are built from: the one given, or the one their
phospholipids belong to (``wen2025`` for triglyceride alone).

### `boonza.grimemadsen.templates(model: 'str | Model' = 'wen2025') -> 'dict[str, Lipid]'`

Each molecule of a set as a straight chain along z, its head up and its last
bead at z = 0: what :func:`boonza.membrane.lay` places.

### `boonza.grimemadsen.forcefield(name: 'str' = 'wen2025') -> 'Model'`

A copy of one of boonza's sets, to change and hand to the builders:

    ff = gm.forcefield("wen2025")
    ff.pair("TGI", "TGT", r0=7.5, rc=16.5)  # only what is named changes
    ff.add_lipid("LPL", ["H", "I", "T"], angle=1.0)
    s = gm.bilayer({"PL": 9, "LPL": 1}, model=ff)

The sets in ``MODELS`` stay as they are.

### `boonza.grimemadsen.Model.pair(self, t1: 'str', t2: 'str', a: 'float | None' = None, b: 'float | None' = None, r0: 'float | None' = None, rc: 'float | None' = None) -> 'tuple'`

a, b, r0, rc of two types, in kT/Å and Å: the named pair, or a push alone.
Any of the four given is set first, the others staying as they were.

### `boonza.grimemadsen.Model.add_lipid(self, name: 'str', types, names=None, angle=None, exclude: 'int' = 3, mass=None, bonds=None) -> 'Molecule'`

Add (or replace) a molecule: a chain of beads of ``types``, head first.

``names``: its beads' names (default: the types, numbered where one repeats).
``angle``: kT/rad², one strength for every three beads in a row (straight at
180°), or one for each, a strength or (theta0 in degrees, strength); None for
no angles.  ``exclude``: two of its beads this many bonds apart or fewer do not
meet (3: none of a four-bead lipid's do; 1: only bonded ones do not).  ``mass``:
g/mol, one or one for each bead (default: the set's).  ``bonds``: (r0 Å, fc
kT/Å²) of each bond down the chain, None for the set's 7.5 Å and its strength.
A type the set has no pair for only pushes every other, at the set's ``A``.

### `boonza.grimemadsen.seipin() -> 'Protein'`

Human seipin's ring of eleven, four residues to a bead, as it was simulated with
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
(``BT``) are tails to the others, and their heads (``BH``) only push.

### `class boonza.grimemadsen.Protein(name: 'str', names: 'tuple', resids: 'tuple', chains: 'tuple', kinds: 'tuple', xyz: 'np.ndarray', bonds: 'tuple', meets: 'dict', radius: 'float' = 0.0, mass: 'float' = 200.0, push: 'float' = 25.0, reach: 'float' = 7.5) -> None`

A coarse-grained protein held in shape by an elastic network.

Its coordinates are in its own frame: z = 0 where the middle of the membrane
goes, z along the membrane's normal, and -z the side that ends up inside a
vesicle.  ``radius`` is how far from its axis it crosses the membrane, which is
what places it on a curved one.  Its beads are of ``kinds``, types beside the
lipids', and ``meets`` says how a kind and a lipid's type meet, (kind, type) ->
(a, b, r0, rc) in kT/Å and Å; a pair that is not named only pushes, at the
set's ``A``.  Two protein beads push each other as :func:`soft` (``push`` kT up to
``reach`` Å), but two built closer than ``reach`` only inside the distance they
were built at, and two joined by the network not at all.

### `boonza.grimemadsen.henm(table, copies: 'int' = 1, temperature: 'float' = 310.0) -> 'list'`

The network of a heterogeneous elastic network model, for ``copies`` of one
chain laid end to end: (i, j, r0 Å, fc kT/Å²).

``table`` is the fluctuation-matching result for one chain, a file or its rows of
``atom i, atom j, r0 (Å), K (kcal/mol/Å²)``, the atoms counted from 1 and a line
that does not begin with a number passed over.  K is of K (r - r0)², and is
turned into kT at ``temperature`` (K), the one it was matched at.

### `boonza.grimemadsen.links(xyz, names, between, cutoff: 'float' = 11.0, k: 'float' = 0.1, skip=(), temperature: 'float' = 310.0) -> 'list'`

Weak springs between beads the network of one chain leaves apart -- two chains
of a ring, or a chain and the lipids it holds: (i, j, r0 Å, fc kT/Å²) for every
two beads closer than ``cutoff`` Å whose names, the earlier bead's first, are one
of ``between``, each at the distance it is at and of ``k`` kcal/mol/Å².  A pair
already in ``skip`` is left as it is.

### `boonza.grimemadsen.soft(a: 'float', rc: 'float') -> 'tuple'`

LAMMPS's ``pair_style soft``, a (1 + cos(pi r / rc)) in kT up to ``rc`` Å, as the
(a, b, r0, rc) of a pair of this model: no push of the model's own, and a pull
turned around, -a pi / rc, that starts at once.  It is how the beads of a
coarse-grained protein meet each other and the lipids they have nothing to do
with: gently, and only when they overlap.

### `boonza.grimemadsen.Model.add_protein(self, protein: 'Protein') -> 'None'`

Make room for a protein: its beads' types, how each meets a lipid's
(``protein.meets``; a pair it does not name only pushes, at the set's ``A``), and
the push between two protein beads, its own or another protein's.

## SIRAH

### `boonza.sirah.sirahize(system, atoms: 'str' = 'protein', *, termini: 'str' = 'Charged', disulfides: 'bool' = True, strict: 'bool' = False, log=None, cofactors: 'bool' = False, cofactor_fc: 'float' = 700.0, cofactor_reach: 'float' = 12.0, cofactor_anchors: 'bool' = True, cofactor_side_chains: 'bool' = False) -> 'Sirahized'`

Map ``system`` onto SIRAH beads and build the topology of each chain.

The beads come from SIRAH's map, their topology from its residue library,
and the angles, dihedrals and 1-4 pairs follow from the bonds, the way
pdb2gmx generates them.  ``termini`` is ``"Charged"`` or ``"Neutral"``,
named as the library's ``.tdb`` files are.  ``strict`` refuses a structure
missing an atom a bead sits on, where the default places the bead against
the bead it bonds to and says so.  A capping group at a chain end (ACE,
NME) is left out, and the end it capped made neutral, as the cap had it.

### `class boonza.sirah.Sirahized(molecules: 'list[Molecule]', positions: 'np.ndarray', cell: 'np.ndarray | None' = None, nrexcl: 'int' = 3, solvent: 'list[tuple[str, int]]' = <factory>, copies: 'list[int]' = <factory>, ss: 'str' = '') -> None`

A coarse-grained system: its molecules, its beads' positions, its box.

### `boonza.sirah.solvate(m: 'Sirahized', padding: 'float' = 10.0, box=None, salt: 'float' = 0.15, neutralize: 'bool' = True, clash: 'float' = 3.0, ion_distance: 'float' = 5.0, seed: 'int' = 0, fit: 'bool' = True, log=None) -> 'Sirahized'`

``m`` in a box of SIRAH's WT4 water, with NaW and ClW ions.

The water is the force field's own equilibrated box, tiled to fill the
cell and cut where it meets the solute: a molecule with any bead within
``clash`` Å of one of the solute's is left out, as SIRAH's tutorial
removes them.  Ions replace whole waters at least ``ion_distance`` Å from
the solute -- enough to cancel the solute's charge, then pairs until the
salt reaches ``salt`` mol/L, counted as SIRAH counts it: one pair for
every 34 waters is about 0.15 M.

``fit`` grows the box to whole tiles of the water box (1.72 nm), so the
water meets itself as it was equilibrated and only the solute displaces
any; cutting mid-tile costs a slab of water at every face.

### `boonza.sirah.map_structure(system, atoms: 'str' = 'protein', log=None, strict: 'bool' = False, cofactors: 'bool' = False) -> 'list[Bead]'`

The beads of ``atoms``, each on the atom SIRAH's map names for it.

A residue the map does not know raises: dropping it would change the chain.
A bead whose atom the structure does not have is placed against the bead the
library bonds it to and reported, since at coarse-grained resolution that is
a guess the next minimisation settles; ``strict`` raises for those too.

### `boonza.sirah.unpack(directory, everything: 'bool' = False) -> 'Path'`

Write the force field a run needs into ``directory``/sirah.ff; return it.

A topology that includes its parameters needs them on disk, and a run
directory that carries its own is one that moves -- in GROMACS as well as
here.  What goes out is what the topology includes and what those files
include in turn, which is the parameters and the solvent: the rest of the
release is read from the archive where boonza needs it (the residue
libraries when it builds a topology, the maps when it places beads, the
water box when it fills one) and has no business in a run directory.

``everything`` writes the release as it ships instead, documentation and
all, for running SIRAH's own tools beside it -- pdb2gmx, say, which reads
the residue libraries.

### `boonza.sirah.backmap(cg, reference=None, positions=None, *, box=None, minimize: 'bool' = True, restraint: 'float' = 50.0, probe_side_chains: 'bool' = False, forcefields=None, log=None)`

The all-atom structure of a SIRAH frame.

``cg`` is the coarse-grained system (a run's ``sirah/cg.dms``); ``positions``
its beads' positions in A for the frame wanted (default: its own).
``reference`` is the all-atom structure the run was built from: a copy of it is
returned with every residue laid on its beads -- matched by chain, residue
number and insertion code -- and, with ``minimize``, relaxed with the mapped
atoms held to their beads by ``restraint`` kcal/mol/A^2 springs (it needs its
hydrogens for that).  Residues of the reference with no beads go with the
residue they are bonded to (ACE and NME caps, which SIRAH drops), and are left
out otherwise (water, a ligand that was not coarse-grained).  Solvent beads are
not turned back.

Without ``reference``, amino acids are built from the bead names
(:func:`from_beads`) and then treated the same way: default protonation states
and no ligands, and only for proteins.

``box``: the frame's cell.  A trajectory is written wrapped, so with a box the
solute's molecules are made whole and brought beside each other first (default:
``cg``'s own cell when the positions are its own; none for ``positions`` given).

``probe_side_chains``: keep a swim probe's side chains alone.  The whole probe is
laid on its beads first, so the side chain is placed as the dipeptide's, and only
then are the caps and the backbone dropped, CA staying as the hydrogen that closes
CB's valence (:func:`_side_chains_only`).  What is left is a small molecule, not an
amino acid, so the minimization parameterizes it with GAFF2 (AmberTools): the
springs that follow hold it by its side-chain beads, the backbone beads having no
atoms left.  It applies to probes alone -- what ``reference`` does not have -- and
a probe with no side chain to keep (glycine, alanine in SIRAH) is dropped.

``forcefields``: as :func:`boonza.viewer.edit.parameterize` takes them
(default: boonza md's, with :data:`NUCLEIC_FORCEFIELD` added for a nucleic acid;
GAFF2 for a ligand, which needs AmberTools).

### `boonza.sirah.from_beads(cg, positions=None, log=None, rules: 'str' = 'sirah', residues=None)`

The all-atom structure built from bead names alone, hydrogens included.
Nothing is minimized here.

``rules="sirah"`` follows SIRAH Tools' backmapping table (:func:`read_table`):
the atoms that sit on beads, and the others placed from them by a distance, an
angle and a dihedral.  Amino acids and DNA; an amino acid the table lacks is
built the other way.  ``rules="ideal"`` lays an ideal residue
(:func:`boonza.peptide`'s) on its beads as a rigid body: amino acids only.

Either way the hydrogens and charged termini are the Amber templates', the
protonation states SIRAH's own (:data:`BUILT_AS`: its neutral epsilon histidine
is HIE), and two bonded sulfur beads are a disulfide.  What the table has no
way to finish here (lipids, glycans, modified residues) and cofactors are
reported and left out: they need the structure the run was built from.

A swim probe, whose beads are named by its sequence, is built as the amino
acids it is, with an ACE and an NME cap: its ends are neutral beads, and a lone
amino acid has no Amber template without them.  ``residues``: only these
residues of ``cg``.

### `boonza.sirah.bead_atoms(cg, aa) -> 'tuple[np.ndarray, np.ndarray]'`

Which atom of ``aa`` each bead of ``cg`` sits on: ``(beads, atoms)``, indices
paired.  Residues are matched by chain, number and insertion code; a residue
SIRAH's map knows by its map (the first of a bead's atom names the residue
has), any other (a cofactor, a bead a heavy atom) by the atoms' own names.
Solvent beads and beads of residues ``aa`` does not have are left out.

### `boonza.sirah.read_table() -> 'dict'`

SIRAH Tools' backmapping table, ``{coarse-grained residue: entry}``: the
all-atom residue it stands for (``name``), the atoms that sit on beads and the
ones placed from three others by a distance, an angle and a dihedral
(``build``), what changes at a chain's ends (``first``, ``last``) and the atoms
written (``print``).  It is SIRAH Tools' own (``sirah_vmdtk.tcl``, GPL v2),
read from its Tcl by ``scripts/gen_sirah_backmap.py``.

## Pockets

### `boonza.pockets.write_fpocket_pdb(system, path, ids=None, model: 'str | None' = None, n_polar: 'bool' = False) -> 'None'`

Write ``system`` (or the atoms ``ids``) as a PDB for fpocket or mdpocket.

### `boonza.pockets.bead_elements(system, ids=None, model: 'str | None' = None, n_polar: 'bool' = False) -> 'list'`

The element to write for each of ``ids``: the real one for all-atom, C or O for beads.

``model`` is ``aa``, ``sirah`` or a Martini model (guessed from the names when
not given).  A Martini system read without its topology takes its bead types
from the force field (:func:`bead_types`).

### `boonza.pockets.bead_types(names, resnames, model: 'str') -> 'list[str]'`

The Martini type of each bead, from its residue's block in the force field.

For a structure read without its topology (a bare .gro or .pdb), which has
bead names and no types.  A backbone bead's type follows the secondary
structure in Martini 2, and the block holds the coil's (P5, or P4 for Ala
and Pro); helix and strand types are N-class there, which the Martini 2
preset counts as polar too, so the polarity fpocket reads is the same.  A
bead the force field has no block for comes back as an empty string.

### `boonza.pockets.martini_polar(bead_type: 'str', n_polar: 'bool' = False) -> 'bool'`

Whether a Martini 2 or 3 bead type is polar.

The size prefix (S, T), Martini 2's amino-acid prefix (A, in the AC1 and AC2
side chains of Leu, Ile and Val) and the label suffixes (d, a, h, e, r, q, p,
n) are ignored: the class letter decides.  A type that is none of these is
taken as polar.

### `boonza.pockets.sirah_polar(bead_name: 'str', charge: 'float') -> 'bool'`

Whether a SIRAH bead is polar: the backbone by name, a side chain by its charge.

### `boonza.pockets.coarse_grain(system, model: 'str', atoms: 'str' = 'protein and not chain "LIG"', drop_unknown: 'bool' = True, cofactors: 'bool' = False)`

``atoms`` of an all-atom ``system`` mapped onto ``model``'s beads, as a System.

``aa`` returns the heavy atoms themselves.  The beads keep the chain names
and residue numbers of the atoms they were mapped from.  ``drop_unknown``
leaves out, with a warning, residues the model has no mapping for (a D-amino
acid, a modified residue) rather than refusing the structure.  ``cofactors``
maps what is no amino acid -- a heme, a metal -- as Martini and SIRAH hold a
cofactor: an inert bead on each heavy atom (an ion's own bead for a lone ion
Martini has one for), rather than leaving it out.

### `boonza.pockets.protein_ids(system, selection: 'str | None' = None) -> 'np.ndarray'`

The protein's atoms or beads, or those of ``selection``, never the probes
and never a virtual site.

A coarse-grained system the ``protein`` keyword finds nothing in is taken by
its residue names (the twenty amino acids, their protonation variants and
SIRAH's names), which a site of that residue would pass for.

### `boonza.pockets.find_fpocket(path=None, program: 'str' = 'fpocket') -> 'Path'`

The ``program`` (fpocket or mdpocket) to run: in ``path``, else in
``$FPOCKET_HOME/bin``, else the one on ``PATH``.

``path`` is the program itself or the directory of an fpocket build (its
``bin/`` is looked in).  It must be the build that reads
``--score_coefficients``, which the tuned presets pass.

### `boonza.pockets.preset(model: 'str') -> 'dict'`

The preset of one model.

### `boonza.pockets.run_fpocket(pdb, flags=(), fpocket=None, quiet: 'bool' = False) -> 'list[Pocket]'`

fpocket on ``pdb`` with ``flags``: its pockets, best first.

The output is fpocket's own, ``<stem>_out`` beside ``pdb``, replaced if it
is there already.

### `boonza.pockets.run_mdpocket(pdb, dcd, prefix, flags=(), fpocket=None) -> 'list[str]'`

mdpocket over a trajectory (``pdb`` and its frames, ``dcd``); returns the command run.

Writes ``<prefix>_freq.dx`` (the share of frames each point is in a pocket)
and ``<prefix>_dens.dx`` (alpha-sphere density) among mdpocket's other files.

### `class boonza.pockets.Pocket(centres: 'np.ndarray', radii: 'np.ndarray', score: 'float', info: 'str' = '', descriptors: 'dict' = <factory>) -> None`

One pocket of one fpocket run, in fpocket's own order.

### `boonza.pockets.frame_pockets(pdb, frames, flags=(), fpocket=None)`

fpocket on each of ``frames`` (positions of the atoms in ``pdb``, in order).

Yields each frame's pockets as FramePockets, with their burial against that
frame.  ``pdb`` is the structure fpocket reads (from
:func:`boonza.pockets.write_fpocket_pdb`); only its coordinates change.

### `boonza.pockets.consensus_pockets(per_frame, cutoff: 'float' = 6.0, crystal=None) -> 'list[ConsensusPocket]'`

Consensus pockets from each frame's pockets (``per_frame``, a list of lists of
FramePocket), ranked; returned in quality order.

``crystal``: the pocket centres of the apo crystal structure in the same frame,
to flag each consensus pocket cryptic when none lies within ``CRYPTIC_CUTOFF``
of it (left as None without them).

### `class boonza.pockets.ConsensusPocket(members: 'list', frames: 'int', open: 'list' = <factory>, cryptic: 'bool | None' = None, core: 'np.ndarray' = <factory>, rank_quality: 'int' = 0, rank_persistence: 'int' = 0, rank_quality_burial: 'int' = 0) -> None`

Pockets of different frames at one place.

### `boonza.pockets.enclosed_core(centres, radii, beads, bead_radii, spacing: 'float' = 2.0) -> 'np.ndarray'`

Grid points (n, 3) of the enclosed core of one pocket (its alpha spheres' ``centres``
and ``radii``) on one frame (``beads`` with per-bead ``bead_radii``).

### `boonza.pockets.bead_radii(types, model: 'str', rule: 'str' = 'sigma') -> 'np.ndarray'`

Radius (A) of each bead from its type: sigma/2 (``rule="sigma"``) or rmin/2 of the
type's self-interaction, read from data/cg_radii/<model>_bead_radii.csv. NaN for a
type the table does not have.  With a loaded topology,
:func:`boonza.sites.particle_radii` reads the same numbers off the force field.

### `boonza.pockets.ppc(pocket, ligand, cutoff: 'float' = 4.0) -> 'bool'`

Whether ``pocket``'s centre lies within ``cutoff`` of an atom of ``ligand``.

### `boonza.pockets.moc(pocket, ligand) -> 'bool'`

fpocket's mutual-overlap criterion for ``pocket``'s alpha-sphere centres.

### `boonza.pockets.volume_overlap(pocket: 'np.ndarray', ligand_atoms) -> 'dict'`

Volume-overlap measures of one pocket (voxels) with one ligand (heavy-atom coordinates).

## Per-format readers and writers (`boonza.io`)

### `boonza.io.load_cif(path, guess_bonds: 'bool' = True, struct_conn: 'bool' = True) -> 'System'`

Read the first data block with an ``_atom_site`` loop.

Bonds are guessed from distances (``guess_bonds``), then the
``_struct_conn`` records (disulfides, covalent links, metal coordination;
not hydrogen bonds or bonds to symmetry copies) are added with
``struct_conn``, as SSBOND/LINK are for PDB files.

### `boonza.io.load_dms(path, structure_only: 'bool' = False, without_tables: 'bool' = False) -> 'System'`

Read a DMS file.

``without_tables`` skips the force field; ``structure_only`` also drops
pseudo particles (atomic number 0).

### `boonza.io.load_gro(path, guess_bonds: 'bool' = True) -> 'System'`

### `boonza.io.load_mae(path, structure_only: 'bool' = False, without_tables: 'bool' = False, ignore_unrecognized: 'bool' = False) -> 'System'`

Read an MAE/CMS file (optionally gzip/bzip2 compressed); all cts go into one System.

For a file that holds several separate structures (poses, a ligand
library), use :func:`iter_mae`, which gives one System per structure.

### `boonza.io.load_pdb(path, guess_bonds: 'bool' = True, conect: 'bool' = True, ssbond: 'bool' = True, link: 'bool' = True) -> 'System'`

Read a PDB file (optionally gzip/bzip2 compressed).

``guess_bonds``: bond atoms by distance (msys rules).  ``conect``,
``ssbond`` and ``link``: apply the file's CONECT, SSBOND and LINK records
on top (see the module notes); all False for msys behavior.

### `boonza.io.load_prmtop(path, coordinates=None, structure_only: 'bool' = False, without_tables: 'bool' = False) -> 'System'`

Read an Amber prmtop (or parm7) file, optionally with coordinates.

``coordinates``: an inpcrd/rst7 file (ASCII) or an Amber NetCDF restart
(positions, velocities and the cell).  ``structure_only`` or
``without_tables`` skip the force-field tables (bonds are still made).

### `boonza.io.load_psf(path, coordinates=None) -> 'System'`

Read a PSF file; ``coordinates``: a file boonza can load with the same
atoms (PDB, CRD-like formats, ...) or an (natoms, 3) array.

### `boonza.io.load_sdf(path) -> 'System'`

Read every entry of an SDF file (optionally gzip/bzip2 compressed).

### `boonza.io.load_top(path, coordinates=None, defines=None, include_dirs=None, structure_only: 'bool' = False) -> 'System'`

Read a GROMACS topology; ``coordinates``: a .gro/.pdb (anything boonza loads).

### `boonza.io.save_cif(system: 'System', path) -> 'None'`

Write an mmCIF file with ``_cell``, ``_symmetry`` and an ``_atom_site`` loop.

### `boonza.io.save_dms(system: 'System', path, structure_only: 'bool' = False) -> 'None'`

Write a DMS file; ``.gz`` / ``.bz2`` suffixes are compressed.

### `boonza.io.save_gro(system: 'System', path, precision: 'int' = 3) -> 'None'`

Write the system as .gro (nm); velocities are written when any is nonzero.

### `boonza.io.save_mae(system, path, structure_only: 'bool' = False, allow_reorder_atoms: 'bool' = False, append: 'bool' = False, merge_cts: 'bool | None' = None) -> 'None'`

Write ``system`` as MAE; ``.gz``, ``.maegz`` and ``.bz2`` names are compressed.

``system`` is one System or a sequence of them, each a separate structure
in the file (read them back one at a time with :func:`iter_mae`).

``merge_cts``: write each System as a single ct, which is how every other
program tells one structure from the next.  The merged ct has the title of
the first ct and the properties of all of them (the first ct's value where
they disagree).  Nothing is lost to boonza: the ct of each atom and every
ct's own title and properties are written too (``i_boonza_ct``,
``boonza_ct_prop``), and reading gives the cts back.  Otherwise there is
one block per ct, and the cts of a System with several are marked "ct k of
n" (``i_boonza_ct_index``, ``i_boonza_ct_count``) so that ``iter_mae``
keeps them together.  The default is to merge when given a sequence, and
not for one System.

### `boonza.io.save_pdb(system: 'System', path, append: 'bool' = False, reorder: 'bool' = False, models='auto', conect='auto') -> 'None'`

Write a PDB file; ``reorder`` groups atoms by chain and residue first.

``models``: "auto" writes one model, or one MODEL per ct when the cts are
an ensemble (same atoms in each); True always one MODEL per ct (msys);
False always one model.  ``conect``: "auto" writes CONECT records for the
atoms whose bonds re-guessing on reading would get wrong; True for every
bonded atom; False never.

### `boonza.io.save_sdf(system: 'System', path, append: 'bool' = False, v3000: 'bool | None' = None) -> 'None'`

Write each ct as one SDF entry; V3000 when forced or above 999 atoms or bonds.

## Periodic geometry (`boonza.pbc`)

Periodic-boundary geometry and fast distances.

Boxes are (3, 3) arrays with the cell vectors as rows (Å); ``None`` or all
zeros means no periodicity, and ``(a, b, c, alpha, beta, gamma)`` is also
accepted.  Orthorhombic boxes use the direct minimum-image rule.  Triclinic
boxes are reduced in fractional coordinates and then the neighboring images
are checked, which gives the true minimum image for any cell shape.
Kernels are numba, parallel over the first set of positions.

    d = distances(a, b, box)                 # (n, m) matrix
    i, j, d = capped_distances(a, b, 5.0, box)
    theta = angles(p0, p1, p2, box)          # radians

### `boonza.pbc.angles(a, b, c, box=None) -> 'np.ndarray'`

Angle a-b-c in radians for every triple.

### `boonza.pbc.as_box(box) -> 'np.ndarray | None'`

(3, 3) cell vectors from a box or ``(a, b, c, alpha, beta, gamma)``; None if not periodic.

### `boonza.pbc.capped_distances(a, b, cutoff: 'float', box=None)`

Pairs (i of a, j of b) within ``cutoff``: returns (i, j, distance) sorted by (i, j).

Periodic searches consider the 27 nearest images, exact while the cutoff
is below half the smallest box width.

### `boonza.pbc.dihedrals(a, b, c, d, box=None) -> 'np.ndarray'`

Dihedral a-b-c-d in radians, in (-pi, pi], IUPAC sign convention.

### `boonza.pbc.distances(a, b, box=None) -> 'np.ndarray'`

All distances between two sets of positions: an (n, m) matrix.

### `boonza.pbc.minimum_image(vectors, box=None) -> 'np.ndarray'`

Shortest periodic images of displacement vectors, shape (n, 3).

### `boonza.pbc.minimum_image_in(vectors, prepared) -> 'np.ndarray'`

:func:`minimum_image` with the box already prepared by :func:`prepare_box`.

### `boonza.pbc.paired_distances(a, b, box=None) -> 'np.ndarray'`

Distance between a[k] and b[k] for every k (bond lengths).

### `boonza.pbc.periodic_pairs(a, b, r: 'float', box)`

Pairs within ``r`` under periodic boundaries, on a cell grid aligned with the box.

``b=None`` gives pairs i < j within ``a``.  Returns (i, j, squared
distance) sorted by (i, j), or None when the box is too small for three
cells of height ``r`` along each cell vector.

### `boonza.pbc.prepare_box(box)`

What the minimum-image kernels need of a box, worked out once.

Inverting a 3x3 matrix is nothing; inverting the same one for every copy of
every frame is most of an analysis.  A caller with a box that holds still
across many calls -- a frame's, against its hundreds of ligand copies --
prepares it here and hands the result to :func:`minimum_image_in`.

### `boonza.pbc.self_distances(a, box=None) -> 'np.ndarray'`

Distances between all pairs i < j of one set, in condensed (scipy pdist) order.

## Other

### `class boonza.BlockAverage(mean: 'float', block_sizes: 'np.ndarray', sem: 'np.ndarray', sem_error: 'np.ndarray') -> None`

Standard error of the mean from blocks of increasing size (see ``block_average``).

### `class boonza.ChainedTrajectory(paths, system=None, format: 'str | None' = None)`

Several trajectory files of one system read as one, in the order given: the
frames of the first, then those of the second, and so on.  Every file must have
the same atoms; each frame keeps the time and step its own file gave it, so the
times start again where a file does.  ``parts`` are the files, opened.

### `class boonza.DRMSD(drmsd: 'float | np.ndarray', plain_drmsd: 'float | np.ndarray | None', pocket: 'np.ndarray', reference_pocket: 'np.ndarray', mapping: 'np.ndarray', mobile_ligand: 'np.ndarray', reference_ligand: 'np.ndarray', reference_distances: 'np.ndarray') -> None`

Outcome of ``drmsd``: pocket-ligand distance RMSD (per frame with ``positions``).

### `class boonza.Density(origin: 'np.ndarray', spacing: 'float', counts: 'np.ndarray', expected: 'float') -> None`

How often the ligand's centroid was in each cell of a grid, and what bulk would give.

``enrichment`` is the map worth looking at: one means as often as
wandering through the box uniformly would explain, and a site is where it
is large.  It is a check on the sites that does not come from clustering
at all.

### `class boonza.Dwell(run: 'int', copy: 'int', first: 'int', frames: 'int', bound: 'bool', censored: 'bool', ended: 'bool' = True) -> None`

One stretch a copy spent in a state, and whether we saw it end.

### `class boonza.Hotspot(family: 'str', center: 'np.ndarray', enrichment: 'float', volume: 'float', points: 'int', ligands: 'int') -> None`

One place a kind of atom gathers, and what says so.

### `class boonza.Interactions(values: 'np.ndarray', residues: 'np.ndarray', where: 'np.ndarray', center: 'float', width: 'float') -> None`

A fingerprint per frame and copy, and which residues its columns are.

### `class boonza.LigandRMSD(rmsd: 'float | np.ndarray', plain_rmsd: 'float | np.ndarray | None', fit_rmsd: 'float | np.ndarray', rotation: 'np.ndarray', translation: 'np.ndarray', mapping: 'np.ndarray', mobile_ligand: 'np.ndarray', reference_ligand: 'np.ndarray') -> None`

Outcome of ``ligand_rmsd``: the protein fit and the ligand RMSD in that frame.

### `class boonza.MoleculeView(pdb: 'str', nframes: 'int', styles: 'list', width: 'int', height: 'int', background: 'str', interval: 'int')`

One 3Dmol.js viewer: shown by Jupyter, or written as a page with ``save``.

### `class boonza.OpenMMForcefield()`

OpenMM XML force field files, read into boonza (see :func:`load_openmm_forcefield`).

### `class boonza.PCA(atoms: 'np.ndarray', mean: 'np.ndarray', variance: 'np.ndarray', components: 'np.ndarray', projections: 'np.ndarray', reference: 'np.ndarray | None') -> None`

Principal components of atomic fluctuations (see ``pca``).

### `class boonza.Pose(center: 'int', frames: 'np.ndarray', population: 'float', spread: 'float') -> None`

One group of frames: its medoid, its share of the frames, its spread.

### `class boonza.PoseSet(poses: 'list[Pose]', labels: 'np.ndarray', distances: 'np.ndarray', merges: 'np.ndarray', cutoff: 'float', min_population: 'float') -> None`

The poses of a trajectory, most populated first.

### `class boonza.Rates(site: 'int', k_off: 'float', k_on: 'float', KD: 'float', dG: 'float', residence_ns: 'float', events: 'int', arrivals: 'int', bound_ns: 'float', unbound_ns: 'float', concentration: 'float', occupancy: 'float', occupancy_from_rates: 'float', dG_interval: 'tuple[float, float]', censored: 'int', occupied_ns: 'float' = 0.0, empty_ns: 'float' = 0.0, dwells: 'list[Dwell]' = <factory>) -> None`

The kinetics of one site, with what they rest on.

### `class boonza.Site(center: 'np.ndarray', points: 'np.ndarray', occupancy: 'float', copy_frames: 'float', runs: 'int', copies: 'int', arrivals: 'int', spread: 'float', volume: 'float' = 0.0, burial: 'float' = 0.0, cells: 'np.ndarray | None' = None, grid_dims: 'np.ndarray | None' = None, grid_origin: 'np.ndarray | None' = None, grid_spacing: 'float' = 1.0, peak: 'np.ndarray | None' = None) -> None`

One place the ligand is found, and the evidence for it.  Sites compare by identity, so
``sites.index(site)`` and ``site in sites`` find this very site in any order.

### `class boonza.SiteSet(sites: 'list[Site]', labels: 'np.ndarray', where: 'np.ndarray', centroids: 'np.ndarray', spacing: 'float', enrichment: 'float', systems: 'list' = <factory>, volume: 'float' = 0.0, density: 'Density | None' = None, occupancy: 'Occupancy | None' = None, drift: 'np.ndarray | None' = None, drift_runs: 'np.ndarray | None' = None) -> None`

The sites of a set of runs, most occupied first.

### `class boonza.Summary(title: 'str', sections: 'list[tuple[str, list[str]]]' = <factory>, data: 'dict' = <factory>) -> None`

A structure summary: ``str()`` for text (Markdown), ``to_dict()`` for data.

### `class boonza.SymmetryRMSD(rmsd: 'float | np.ndarray', plain_rmsd: 'float | np.ndarray | None', mapping: 'np.ndarray', mobile_atoms: 'np.ndarray', reference_atoms: 'np.ndarray', isomorphisms: 'int | None' = None, truncated: 'bool' = False) -> None`

Outcome of ``symmetry_rmsd``.

### `class boonza.ViparrForcefield(name: 'str', rules: 'Rules', templates, params: 'dict', cmaps=())`

A viparr force field: rules, templates, parameter tables and CMAP grids.

``params[table]`` lists the :class:`ParamRow` of each parameter file in
file order; ``cmaps[k - 1]`` is the grid that ``cmapid`` ``cmapk`` names,
an array of (phi, psi, energy) rows.

### `boonza.block_average(values, min_blocks: 'int' = 4) -> 'BlockAverage'`

Flyvbjerg-Petersen blocking of a time series (for example an RMSD or Q per frame).

For blocks of 1, 2, 4, ... frames (at least ``min_blocks`` blocks; a
remainder is dropped), the standard error of the mean is estimated from
the spread of the block means.  It grows with the block size until blocks
are longer than the correlation time, then levels off at the true error
(``estimate``).

### `boonza.bound_frame(counts) -> 'int'`

A typical bound frame: the median of the frames that touch the protein.

The *most* contacting frame is by construction an outlier -- the one where
a loop happened to close in -- and letting it decide the pocket lets one
frame speak for the run.

### `boonza.build_constraints(system: 'System', atoms=None, keep: 'bool' = False, exclude=()) -> 'None'`

Add viparr's constraints to a parameterized system, in place.

A heavy atom and the hydrogens bonded to it become one ``constraint_ahN``
term (heavy atom first, lengths from ``stretch_harm``); a water oxygen
with two hydrogens becomes ``constraint_hoh`` (with the H-O-H angle from
``angle_harm``). The ``stretch_harm`` and ``angle_harm`` terms they
replace get ``constrained = 1``, so :func:`boonza.to_openmm` turns them
into OpenMM constraints (``keep=True`` leaves them unconstrained).
``atoms`` limits the atoms considered; ``exclude`` skips kinds such as
``"hoh"`` or ``"ah1"``. Existing constraints of those atoms are replaced.

### `boonza.canonical_forcefield(system)`

A copy of ``system`` whose force field has one form for each interaction.

Programs write the same force field differently: one periodic torsion
term per periodicity or several per row, k with phase 0 or -k with phase
180, 1-4 electrostatics and Lennard-Jones in one term or two, a sigma for
atoms without Lennard-Jones or not.  Here every ``dihedral_trig`` and
``improper_trig`` term of an atom tuple (read in either direction) is
summed into the Fourier coefficients of table ``dihedral_fourier``
(E = c0 + sum_n a_n cos(n phi) + b_n sin(n phi)), ``pair_12_6_es`` terms
are summed per atom pair, sigma is 0 where epsilon is 0, and terms whose
energy is zero are dropped, so :func:`diff` sees only differences that
change the energy.

### `boonza.contact_frequency(system, sel1, sel2=None, positions=None, cutoff: 'float' = 4.5, level: 'str' = 'residue', periodic: 'bool' = True)`

How often each pair is in contact: (rows, cols, fraction of frames).

A residue pair (``level="residue"``) is in contact in a frame when any of
their atoms are within ``cutoff`` Å; ``level="atom"`` uses atom pairs.
``rows`` and ``cols`` are residue (or atom) indices of ``sel1`` and
``sel2``, and the matrix has one fraction per (row, col).  Without
``sel2`` the pairs are within ``sel1``, excluding a residue (atom) with
itself.  With ``periodic``, distances use each frame's box.

### `boonza.coverage(pocket, ligand, within: 'float' = 1.5) -> 'float'`

The share of ``ligand``'s atoms lying inside ``pocket``, 0 to 1.

An atom is inside where a cell of the pocket is ``within`` angstroms of it.
This is the measure that says whether the pocket holds the binding mode
rather than merely sitting beside it: a pocket can pass :func:`dca` on one
corner and cover almost none of the ligand.

Give it the ligand's heavy atoms; hydrogens the model never had would count
against a coarse-grained pocket for being absent from it.

### `boonza.ctmd`

### `boonza.dca(pocket, ligand) -> 'float'`

Distance from ``pocket``'s centre to the closest atom of ``ligand``, in A.

The DCA of the pocket-prediction benchmarks, which count a prediction right
within :data:`DCA_HIT`.  ``pocket`` is a :class:`Site` or the points of one,
``ligand`` the atoms of the known ligand in the same frame of reference --
which for a holo structure means superposed on the run's own, since every
site is measured in the reference's frame.

It is the lenient of the two measures: a small pocket beside the ligand
passes it while enclosing little of it, which is what :func:`coverage` asks.

### `boonza.dcc(pocket, ligand) -> 'float'`

Distance from ``pocket``'s centre to ``ligand``'s centroid, in A -- the DCC
the same benchmarks report beside :func:`dca`, and the harsher of the two on a
pocket that runs past one end of the ligand.

### `boonza.dpa(pocket, ligand) -> 'float'`

Distance from ``pocket``'s busiest point to the closest atom of ``ligand``.

:func:`dca` measured from the centre, which is the mean of a pocket's cells
and so sits between the lobes of a pocket that has more than one.  This
measures from the peak of the ligand's own density instead -- where it sat
most rather than the middle of where it sat -- which is the same number for
a round pocket and a smaller one for a long or a merged one.  Reported
beside DCA rather than in place of it: the benchmarks are quoted on DCA.

### `boonza.drmsd(system, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and name CA', cutoff: 'float' = 8.0, positions=None, reference_ligand=None, reference_protein=None, symmetry: 'bool' = True, heavy_only: 'bool' = True, bond_orders: 'bool' = False, periodic: 'bool' = True) -> 'DRMSD'`

Distance RMSD (Å) between pocket atoms and ligand atoms, against a reference.

The pocket is the ``protein`` atoms within ``cutoff`` Å of the ligand in
the reference.  8 Å, not 5: an alpha carbon sits behind its own side chain,
so 5 leaves very few of them -- a 51-heavy-atom ligand in PANX1's pore had
3 within 5 Å against 20 within 8.  A handful of pairs still measures the
drift, but which of them falls inside the cutoff is then a knife-edge, so
two ligands in one pocket can end up measured against different atoms, and
the spread of what protein motion alone contributes was three times wider
(±0.10 Å against ±0.045 Å under 0.3 Å of backbone jitter).  Widening
further dilutes instead: the answer to 1 Å of ligand falls 0.59, 0.56, 0.55
Å as the cutoff goes 5, 8, 10, for pair counts of 153, 1020 and 2295.

For every frame, the (pocket x ligand) distance matrix
``d`` is compared with the reference matrix: ``sqrt(mean((d - d_ref)**2))``.
No superposition is needed, and the ligand's internal distances are not
included.

``reference``: a System (a crystal structure, say), or None for the first
frame of ``positions`` (the system's own coordinates without it), as in a
"drift from frame 0" analysis.  Protein atoms are paired between the two
systems in selection order (``reference_protein`` defaults to
``protein``; the counts must agree).  Ligand atoms are paired by symmetry:
with ``symmetry=True`` each frame uses the element- and bond-preserving
atom mapping with the smallest dRMSD (exact, like ``symmetry_rmsd``), so a
flipped ring or swapped carboxylate oxygens do not count as motion;
``plain_drmsd`` pairs the ligand atoms in listed order.

``positions``: one frame, an (nframes, natoms, 3) array, a Frames block or
a Trajectory (read chunk by chunk, only pocket and ligand atoms).  With
``periodic=True`` distances use the minimum image of each frame's box (the
system's cell for plain arrays).

### `boonza.dwells(found, site: 'int', hysteresis: 'float' = 2.0, quantile: 'float' = 0.9) -> 'list[Dwell]'`

The stretches each copy spent in ``site`` and out of it.

A copy enters when its centroid comes within ``r_in`` -- the distance
holding ``quantile`` of the site's own frames -- and leaves only past
``hysteresis`` times that.  The first and last stretch of every copy are
censored: they were cut by the trajectory, not by the ligand.  The first
still ended where it was seen to, and a dwell without memory makes that an
event like any other -- with twenty copies, the first arrival of each is
most of the arrivals there are; the last did not end at all.

### `boonza.feature_maps(system, runs=None, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', align: 'str' = 'protein and name CA', families=('Donor', 'Acceptor', 'Aromatic', 'Hydrophobe', 'PosIonizable', 'NegIonizable'), spacing: 'float' = 1.0, periodic: 'bool' = True, backbone: 'bool' = False, glue: 'str | None' = None) -> 'dict[str, Density]'`

A map per feature family: how much more often than bulk each kind is found where.

Every map shares one grid, so they can be read against each other -- a
place that wants an acceptor and not a donor is the interesting kind.
Bulk is worked out per family, from that family's own count, so a ligand
set rich in one kind does not make its map look hot everywhere.

### `boonza.feature_points(system, positions=None, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', align: 'str' = 'protein and name CA', families=('Donor', 'Acceptor', 'Aromatic', 'Hydrophobe', 'PosIonizable', 'NegIonizable'), periodic: 'bool' = True, backbone: 'bool' = False, glue: 'str | None' = None) -> 'tuple[dict, np.ndarray]'`

``({family: (n, 3) positions}, {family: (n,) which copy})`` in the reference's frame.

### `boonza.find_unmatched(system: 'System', forcefields, path=None) -> 'list[list[int]]'`

Residue groups that ``forcefields`` cannot parameterize.

A group is a set of bonded residues without a matching template, plus the
residues bonded to them other than through a peptide bond or disulfide
(the residue a covalent ligand is bound to).  Returns residue indices.

### `boonza.from_smiles(smiles: 'str', name: 'str' = 'LIG', seed: 'int' = 42, optimize: 'bool' = True, conformers: 'int' = 1) -> 'System'`

A 3D molecule from a SMILES string (through RDKit).

Hydrogens are added, ``conformers`` conformers are embedded (RDKit ETKDG,
from random coordinates where its own start fails; reproducible with ``seed``) and, with
``optimize``, minimized with MMFF94 (UFF when MMFF lacks parameters); the
lowest-energy one is kept.  Bond
orders, formal charges and stereochemistry come from the SMILES; a
stereocentre it leaves open comes out either way, with a warning.  The molecule is one
residue named ``name`` with atoms named C1, C2, ..., H1, ...

### `boonza.gaff`

### `boonza.gaff2_patch(system: 'System', forcefields=(), *, charges=None, parents=None, gaff: 'str' = '2.11', charge_method: 'str' = 'bcc', charge_geometry: 'str' = 'optimized', amberhome=None, workdir=None, path=None, protein_extent: 'str' = 'matched', draw=None, tag=None, pseudopeptide: 'str' = 'off', pseudopeptide_partial: 'float | None' = None, pdf=None) -> 'ViparrForcefield'`

A viparr patch with GAFF2 templates for what ``forcefields`` cannot parameterize.

``forcefields`` is the list to be given to :func:`boonza.parameterize`;
the patch is for the Amber protein force field among them (the first with
amino-acid templates, see :func:`host_index`) and is merged onto it::

    patch = boonza.gaff2_patch(system, ["aa.amber.ff14SB", "water.tip3p"])
    ff = boonza.merge_forcefields("aa.amber.ff14SB", patch)
    out = boonza.parameterize(system, [ff, "water.tip3p"])

With no force fields, the patch is a complete GAFF2 force field.

Each group from :func:`find_unmatched`, capped with ACE/NME where it is
bonded to a protein, is typed and charged by :func:`run_gaff2`.  Atoms of
an amino acid keep the types and charges of its parent residue's template
as far as each atom and its bonded neighbours match it. The parent is the
one ``parents`` gives (residue name to standard residue, as
``{"MSE": "MET"}``), else the file's (PDB ``MODRES``, mmCIF
``_pdbx_struct_mod_residue``), else the PDB dictionary's
(:data:`KNOWN_PARENTS`), else the template that matches best; a guess
that is ambiguous or misses the backbone and CB raises. Backbones are
found by atom names or by structure and templates matched by bond graph,
so names are not needed; only residues in a chain, or with a parent
named, count as amino acids. The patch's ``parents`` attribute lists
each choice.
Each residue is brought to its formal charge (``charges`` maps residue
names to charges where the input has none) by shifting its GAFF2 atoms
evenly. GAFF2 types are suffixed per group (``c3~1``) so groups never
share parameters; templates pin the elements (and, across bonds other than
peptide bonds, the residue formulas) of their external atoms, so a Cys
bound to a ligand takes its own template rather than CYX, even when the
ligand is bound through a sulfur.
``workdir`` keeps the AmberTools files, one directory per template.

``protein_extent``: "matched" keeps protein types on every amino-acid
atom that matches its parent with all its neighbours; "cb" only on the
backbone (N, H, CA, HA, C, O, and OXT or H1-H3 at the termini), CB and
the hydrogens on CB, so everything past CB is GAFF2. ``draw``: a
directory for ``covalent_<residues>.png``, a 2D drawing of each covalent
adduct (a ligand bound to an amino acid other than by a peptide bond)
with heavy atoms colored by where their types come from. ``tag`` makes
the GAFF2 types (``c3~<tag>``) and template names of this patch unique,
so patches made separately (one per ligand) can join one force field.

``pseudopeptide`` (:data:`PSEUDOPEPTIDE`) looks for amino acids inside a
residue that is not one itself: a ligand that is part peptide, drawn or
read as one molecule.  Each N-CA-C(=O) in it is compared with the protein
force field's own templates.  A *residue match* is a whole template found
atom for atom, hydrogens and all (ALA, LYS, a charged N-terminal NALA...),
and with it the ACE, NME or NHE cap bonded to it; a *backbone match* is
what is left where the side chain is not a standard one: the backbone on
alanine's types, glycine's (no side chain) or proline's (a ring back to
N), the side chain GAFF2.  Matched atoms take the protein types, so every
bond, angle, torsion and improper among them and the CMAP of each matched
N-CA-C are the protein force field's; terms that touch a GAFF2 atom are
GAFF2's.  "protein" copies the template charges as well and brings the
residue back to its formal charge by shifting the GAFF2 atoms evenly;
"types" keeps AM1-BCC charges on every atom.  Such a molecule is charged
at its reference conformer whatever ``charge_geometry`` says.  The
patch's ``units`` attribute lists what was found, and ``pdf`` (a file) or
``draw`` (a directory, ``pseudopeptide_<residue>.pdf``) gets a 2D drawing
of the molecule on a transparent page, the atoms with protein parameters
on yellow.

### `boonza.grimemadsen`

### `boonza.guess_bond_orders(system, atoms=None, force: 'bool' = False) -> 'int'`

Double and triple bonds from names (amino acids) and geometry (the rest), in
place.  A molecule of ``atoms`` (default all) that has a bond above single
already is left as it is, unless ``force``: a ligand with no orders is given
them beside a protein that has its own.  Returns the number of bonds made
double or triple.

### `boonza.hotspots(maps, enrichment: 'float' = 20.0, min_volume: 'float' = 3.0) -> 'list[Hotspot]'`

The peaks of the maps: what to put where, most enriched first.

A hotspot is a connected region a family visits at least ``enrichment``
times more often than bulk would explain, of at least ``min_volume`` A^3
so that a single lucky frame is not one.  ``ligands`` counts the distinct
molecules that put a feature there, which is the part worth trusting: a
place five unlike molecules choose is a better bet than one a single
molecule sat in for a long time.

### `boonza.interaction_fingerprints(system, positions=None, ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and noh', center: 'float' = 4.0, width: 'float' = 1.0, residues=None, periodic: 'bool' = True) -> 'Interactions'`

How near the ligand comes to each residue, per frame, softened to 0-1.

Every copy of the ligand -- one per molecule of the selection -- gives one
fingerprint per frame.  ``residues`` fixes the columns, which is what lets
fingerprints from different ligands, or different systems with the same
protein, be compared: pass the ``residues`` of an earlier result.

### `boonza.kinetics(system, found, site: 'int', interval_ns: 'float', temperature: 'float' = 298.0, hysteresis: 'float' = 2.0, quantile: 'float' = 0.9, bootstrap: 'int' = 400, seed: 'int' = 0, volume_A3: 'float | None' = None) -> 'Rates'`

Affinity, rates and residence time of one site, with an interval from resampling.

``interval_ns`` is the time between frames.  ``KD`` is the site's occupancy:
the free-ligand concentration times the time the site is empty over the
time it holds a copy, and ``dG`` is RT ln of it.  The concentration is
counted per frame, from the copies not in the site and the box volume, so
it falls as copies bind.  The volume is the mean of the boxes the frames
actually had, which under a barostat is not the box the structure file
carries; ``volume_A3`` overrides it.  The interval comes from resampling
whole runs with replacement, which carries run-to-run disagreement that a
count cannot see; with one run it is the stretches the site spent occupied
and empty that are resampled instead.

Rates rest on completed events: ``k_off`` is departures over the time
copies spent in the site, ``k_on`` arrivals over the time the site was
empty, weighted by the concentration.  A dwell the trajectory cut short
counts its time and not its ending, so a run stopped early -- by the wall
clock or by ``--early-stop`` -- biases nothing.

### `boonza.known_ligand(holo, reference, ligand: 'str | None' = None, align: 'str | None' = None) -> 'tuple[np.ndarray, dict]'`

A holo structure's ligand, moved into ``reference``'s frame.

``(heavy atoms (n, 3), what was used)``.  Every site and pocket is measured in
the reference's frame, so a crystal structure of the same protein with
something bound only means anything there: its backbone is superposed on the
reference's by sequence, and the ligand carried along by the same transform.

``align`` is the backbone to fit; by default alpha carbons against whatever
the reference calls its backbone (``CA``, Martini's ``BB``, SIRAH's ``GC``).
``ligand`` selects what was bound; by default the largest residue that is
neither protein nor nucleic nor one of :data:`NOT_A_LIGAND`.  A structure with
several copies of the protein is fitted by each in turn and the closest kept,
since a crystal's chains are the same protein in different places.

### `boonza.ligand_centroids(system, positions=None, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', align: 'str' = 'protein and name CA', periodic: 'bool' = True, occupancy: 'Occupancy | None' = None, radius: 'str | None' = 'sigma', drift: 'list | None' = None, glue: 'str | None' = None) -> 'tuple[np.ndarray, np.ndarray, np.ndarray]'`

``(centroids (nframes ncopies, 3), (frame, copy) of each, the box volume of each)``.

The volumes come from the frames themselves, not from the system's stored
cell: under a barostat the box is not what the structure file says, and
the concentration a rate is measured against depends on it.

Each copy of the ligand -- one per molecule of the selection -- gives one
centroid per frame, taken in the copy's own periodic image and then moved
to the image nearest the protein.  The frame's ``align`` atoms are
superposed on the reference's, and the same transform is applied to the
centroid, so points from different runs live in one frame of reference.

### `boonza.ligand_features(system, ligand: 'str' = 'not (polymer or water or ions) and noh', families=('Donor', 'Acceptor', 'Aromatic', 'Hydrophobe', 'PosIonizable', 'NegIonizable'), backbone: 'bool' = False) -> 'list[list[tuple]]'`

Per ligand copy, ``[(family, atom indices), ...]`` as RDKit types them.

A feature is placed at the centre of its atoms, so an aromatic ring counts
once at the middle of the ring rather than six times around it.
``ZnBinder`` and ``LumpedHydrophobe`` are left out: the first is a special
case and the second repeats what ``Hydrophobe`` already says.

Coarse-grained beads are typed by what they stand for instead, since they
have no element or valence for RDKit to read
(:mod:`boonza.martini.features`, :mod:`boonza.sirah.features`);
``backbone`` then also types the backbone beads, which every residue has.
SIRAH is the finer of the two: its hydroxyl is an oxygen bead and a
hydrogen bead, so the acceptor and the donor are separate features where
Martini has one bead that is both.

### `boonza.ligand_rmsd(mobile, reference, ligand: 'str' = 'not (polymer or water or ions) and noh', reference_ligand=None, fit: 'str' = 'protein and name CA and not resname NMA NME ACE', reference_fit=None, align: 'str | None' = 'order', positions=None, heavy_only: 'bool' = True, bond_orders: 'bool' = False, apply: 'bool' = False) -> 'LigandRMSD'`

Superpose ``mobile`` onto ``reference`` by protein atoms, then the ligand RMSD.

The docking-pose RMSD: ``fit`` atoms (C-alpha by default) are superposed,
the transform moves the whole mobile system (ligand included), and the
ligand RMSD is the symmetry-corrected, in-place RMSD between the ligand
atoms (``ligand``/``reference_ligand`` selections; by default everything
that is not protein, nucleic acid, water or ions, without hydrogens).
``align``: "order" pairs the fit atoms in order (same protein);
"sequence" uses ``boonza.matchmaker`` (different sequences or numbering);
None when the two are already in one frame.

``positions``: mobile coordinates instead of ``mobile.positions``: one
frame, an (nframes, natoms, 3) array, a Frames block or a Trajectory.
Every frame is fitted on its own and the results are arrays with one value
per frame (rotations (nframes, 3, 3)); trajectories are read chunk by
chunk, only the fit and ligand atoms.  With ``align="sequence"`` the
residue pairing comes from the first frame.  ``apply`` moves ``mobile``
(single structures only).

### `boonza.load_forcefield(name, path=None, require_rules: 'bool' = True) -> 'ViparrForcefield'`

Read a viparr force field: a directory, a name in ``path`` (default
``$VIPARR_FFPATH``), or a name in the viparr-ffpublic copy bundled with
boonza (see :func:`bundled_version`).

``require_rules=False`` reads a patch that has no ``rules`` file (for
:func:`merge_forcefields`).

### `boonza.load_openmm_forcefield(*files) -> 'OpenMMForcefield'`

Read OpenMM force field XML files, as ``openmm.app.ForceField(*files)`` does.

A name that is not a path is looked up in the OpenMM XML files bundled
with boonza (OpenMM 8.6.1, :func:`bundled_version`), then in the
installed OpenMM's data directories, so
``load_openmm_forcefield("amber19-all.xml", "amber19/opc.xml")`` reads the
same files whatever OpenMM is installed. ``<Include>`` files are followed.
``files`` of the result says where each came from (``bundled:`` names).

### `boonza.merge_forcefields(base, patch, append_only: 'bool' = False, path=None) -> 'ViparrForcefield'`

``base`` with ``patch`` merged in, as viparr's ``-m`` (or ``-a`` with
``append_only``) options do.

Templates of the patch replace templates of the same name; parameter rows
of the patch replace the rows of ``base`` with the same types, and rows
with new types go first; CMAP grids are replaced. Rules merge (plugins
and info are joined; functional forms and scale factors must agree).
``append_only`` refuses to replace anything. ``base`` and ``patch`` may
be force fields or names in ``path``; neither is modified.

### `boonza.mmff_patch(system: 'System', forcefields=(), *, ligandff: 'str' = 'mmff94', charges=None, path=None, tag=None, bound: 'str' = 'raise') -> 'ViparrForcefield'`

A viparr patch with MMFF94 templates for what ``forcefields`` cannot parameterize.

Used like :func:`boonza.gaff2_patch`, and merged the same way::

    patch = boonza.mmff_patch(system, ["aa.amber.ff19SB", "water.tip3p"])
    ff = boonza.merge_forcefields("aa.amber.ff19SB", patch)
    out = boonza.parameterize(system, [ff, "water.tip3p"])

Each group from :func:`boonza.find_unmatched` must be one free molecule in
one residue; anything bonded to the protein, and any amino acid, raises
and points at GAFF2 -- or, with ``bound="skip"``, is left without a
template for GAFF2 to make.  ``ligandff`` is "mmff94" or "mmff94s"
(:data:`VARIANTS`).  The partial charges are MMFF94's, from the formal
charges and bond orders of the input: ``charges`` (residue name to net
charge) can only confirm them.  ``tag`` makes the types (``C1~<tag>``)
and template names of this patch unique, so patches made separately can
join one force field.  With no force fields, the patch is a complete
force field.

What the energy is, and what it is not, is in :mod:`boonza.mmff`.

### `boonza.native_contacts(system, sel1, sel2, positions=None, reference=None, radius: 'float' = 4.5, method: 'str' = 'hard_cut', beta: 'float' = 5.0, lambda_constant: 'float' = 1.8, periodic: 'bool' = True) -> 'np.ndarray'`

Fraction of native contacts Q in each frame (MDAnalysis Contacts).

Native contacts are the ``sel1`` x ``sel2`` atom pairs within ``radius``
Å in ``reference`` (a System with the same selections; default the
system's own coordinates), with reference distances r0.  ``method``:
"hard_cut" counts r <= r0, "radius_cut" counts r <= radius, "soft_cut"
is Best, Hummer and Eaton's 1 / (1 + exp(beta (r - lambda_constant r0)))
with beta in 1/Å.  With ``periodic``, distances use each frame's box (and
the reference cell).

### `boonza.neutralize(system: 'System', cation='Na', anion='Cl', charge='formal_charge', chain: 'str' = 'ION', chain2: 'str' = 'ION2', solute_pad: 'float' = 5.0, ion_pad: 'float' = 3.0, water_pad: 'float' = 0.0, concentration: 'float' = 0.0, keep: 'str' = 'none', random_seed: 'int' = 0) -> 'System'`

Replace water molecules with ions (msys ``dms-neutralize``).

Enough counterions are added to cancel the solute's charge (the sum of
``charge``: "formal_charge", "charge", or a number), then ion pairs up to
``concentration`` (mol/L, counted against the waters as msys does).
Waters within ``solute_pad`` of anything that is not water, or matching
``keep``, are never replaced; they are picked in a random order fixed by
``random_seed``.  As in msys, candidate waters closer than
``ion_pad`` squared (Å) to an earlier pick are skipped.  Ions sit at the
replaced water's mass-weighted center, in a new ct: counterions in chain
``chain`` and the others in ``chain2``, numbered from 1.  Unlike msys,
ions get their element mass.

### `boonza.openff_patch(system: 'System', forcefields=(), *, ligandff: 'str' = 'openff-2.2.1', charges=None, charge_model: 'str' = 'auto', charge_method: 'str' = 'bcc', charge_geometry: 'str' = 'optimized', amberhome=None, path=None, tag=None, bound: 'str' = 'raise', pseudopeptide: 'str' = 'off') -> 'ViparrForcefield'`

A viparr patch with OpenFF templates for what ``forcefields`` cannot parameterize.

Used like :func:`boonza.gaff2_patch`, and merged the same way::

    patch = boonza.openff_patch(system, ["aa.amber.ff19SB", "water.tip3p"])
    ff = boonza.merge_forcefields("aa.amber.ff19SB", patch)
    out = boonza.parameterize(system, [ff, "water.tip3p"])

Each group from :func:`boonza.find_unmatched` must be one free molecule in
one residue; anything bonded to the protein, and any amino acid, raises
and points at GAFF2 -- or, with ``bound="skip"``, is left without a
template for GAFF2 to make (:func:`ligand_patch` does both).  ``ligandff``
is an OpenFF force field openmmforcefields has (``openff-2.2.1``, Sage).
``charges`` maps residue names to formal charges where the input has none.
``charge_model`` (:data:`CHARGE_MODELS`) says where partial charges come
from: by default what the force field specifies, NAGL for openff-2.3.0
and AM1-BCC before it.  ``charge_method`` and ``charge_geometry`` are
:func:`boonza.gaff.run_gaff2`'s, which computes AM1-BCC charges; NAGL
charges need neither, and no AmberTools.  ``tag`` makes the types (``C1~<tag>``) and template
names of this patch unique, so patches made separately can join one force
field.  With no force fields, the patch is a complete force field.

### `boonza.parameterize(system: 'System', forcefields, *, rename_atoms: 'bool' = False, rename_residues: 'bool' = False, fix_masses: 'bool' = True, fatal: 'bool' = True, cmap_chirality: 'bool' = True, reorder_ids: 'bool' = True, constraints: 'bool' = True, path=None) -> 'System'`

A copy of ``system`` with a force field from viparr force fields.

``forcefields`` is a list of :class:`ViparrForcefield` objects, names in
``path`` (default ``$VIPARR_FFPATH``) or directories. Each molecule takes
its parameters from the first force field whose templates match all its
residues, so list the force field you trust most first; combine
force fields into one with :func:`merge_forcefields`.

The input's force field and pseudo particles are dropped; virtual sites
come from the templates. ``rename_atoms``/``rename_residues`` copy names
from the matched templates. ``fix_masses`` gives all atoms of an element
the median of their masses, as viparr does by default. ``fatal=False``
turns missing parameters into warnings. ``cmap_chirality=False`` applies
L CMAP grids to D residues as viparr does. Pseudo particles go
right after their parent atoms, so every residue's atoms stay together as
OpenMM requires (viparr's ``--reorder-ids``); ``reorder_ids=False``
appends them after all real atoms, as viparr does by default.
``constraints`` adds viparr's constraints (see :func:`build_constraints`),
as viparr does by default.

### `boonza.parameterize_openmm(system: 'System', forcefield, *, constraints=None, rigid_water=None, hydrogen_mass=None, residue_templates=None, ignore_external_bonds: 'bool' = False) -> 'System'`

A copy of ``system`` with the force field OpenMM's ``createSystem`` would build.

``forcefield`` is an :class:`OpenMMForcefield` or XML file names (as for
``openmm.app.ForceField``).  ``constraints`` is None, ``"hbonds"``,
``"allbonds"`` or ``"hangles"``; ``rigid_water`` (default: the templates'
choice, rigid) makes residues named HOH rigid; ``hydrogen_mass`` (amu)
repartitions mass onto hydrogens.  Constrained bonds and angles stay in
their tables, marked ``constrained``, and the constraints go to
``constraint_ahN``/``constraint_hoh`` tables.  ``residue_templates`` maps
residue indices to template names.

### `boonza.pca(system, positions=None, sel='name CA', align: 'bool' = True, n_components=None) -> 'PCA'`

Principal component analysis of the ``sel`` atoms over frames (MDAnalysis PCA).

With ``align`` every frame is first superposed on the first frame (as
MDAnalysis does); the covariance of the fitted coordinates is divided by
nframes - 1.  Components come from a singular value decomposition of the
centered frames, so at most min(nframes, 3 natoms) are returned (the rest
have zero variance), each with its largest element positive.

### `boonza.peptide(sequence: 'str', conformation='helix', seed: 'int' = 0, optimize: 'bool' = True) -> 'System'`

A peptide built from a one-letter sequence (through RDKit).

``conformation``: "helix", "sheet", "extended", "polyproline", one
(phi, psi) pair, or one pair per residue (degrees).  The chain is built
by RDKit with PDB atom and residue names -- hydrogens included, which
RDKit itself does not name -- every peptide bond is set trans, and
phi/psi are set residue by residue (proline's phi is fixed by its
ring).  With ``optimize`` the structure is minimized with MMFF94
while phi/psi are held, so side chains relax without losing the
backbone (omega included).  Termini are free amine and acid, as RDKit
builds them.

### `boonza.plot_interactions(fingerprints, system, path, share: 'float' = 0.2, labels=None, order: 'bool' = True) -> 'bool'`

Draw what each ligand touches as a heatmap; False without matplotlib.

Rows are the fingerprints, columns the residues any of them comes near.
The colour is one hue from light to dark because the value is a magnitude:
a rainbow would invent boundaries where the data has none.  With ``order``
the rows are arranged so that ligands which agree sit together, which is
what makes two ways of binding one site visible as two blocks.

### `boonza.pocket_contacts(system, positions=None, ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and name CA', cutoff: 'float' = 5.0, periodic: 'bool' = True) -> 'tuple[np.ndarray, np.ndarray]'`

``(protein atoms in contact per frame, share of frames each is in contact)``.

One chunked pass, reading only the ligand and the candidate protein
atoms.  The per-frame count says whether the ligand is bound at all,
without caring which pose it is in; the per-atom share says which atoms a
pocket is really made of, over the whole run rather than in one frame.

### `boonza.pose_distances(system, positions=None, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and name CA', pocket_cutoff: 'float' = 8.0, pocket=None, symmetry: 'bool' = True, heavy_only: 'bool' = True, bond_orders: 'bool' = False, periodic: 'bool' = True) -> 'np.ndarray'`

The (nframes, nframes) dRMSD matrix of a trajectory, in A.

Every frame becomes the matrix of distances between the pocket atoms --
the ``protein`` atoms within ``pocket_cutoff`` A of the ligand in the
reference -- and the ligand atoms, and two frames are compared by the
RMS difference of those distances.

``reference``: a System (a crystal structure, or a frame where the ligand
is bound), or None for the first frame.  It decides which atoms the
pocket is made of, so a run that starts with the ligand elsewhere -- out
in bulk, or not yet settled -- wants one rather than its own first frame.
:func:`pocket_contacts` and :func:`bound_frame` find a fair one.

``pocket``: the pocket atoms themselves, as a selection or atom indices,
when you would rather say than have it worked out -- from the atoms a
site contacts over many runs, say.  ``protein``, ``pocket_cutoff`` and
the reference then do not enter into which atoms are used.

With ``symmetry`` each frame's ligand
atoms are first matched to the first frame's, so equivalent atoms do not
count as motion.  That mapping is chosen once per frame rather than once
per pair, which is what keeps this quadratic in frames but linear in
symmetry searches; when two frames would rather be compared through
different mappings the distance between them is an upper bound.

### `boonza.poses(system, positions=None, reference=None, cutoff: 'float' = 1.5, min_population: 'float' = 0.02, ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and name CA', pocket_cutoff: 'float' = 8.0, pocket=None, symmetry: 'bool' = True, heavy_only: 'bool' = True, bond_orders: 'bool' = False, periodic: 'bool' = True) -> 'PoseSet'`

The poses a trajectory holds, most populated first.

``pocket_cutoff`` is 8 A, as :func:`boonza.drmsd`'s is: an alpha carbon sits
behind its own side chain, so 5 leaves too thin a frame to fix a pose in
space.  It is the frame poses are measured against, not a contact distance
-- :func:`pocket_contacts` keeps 5 A, where a contact means something.
``cutoff`` below is in dRMSD, so it does not follow: widening the pocket
lowers the dRMSD a given motion gives by about 5%, which makes the same
``cutoff`` group very slightly more freely than it did at 5 A.

Frames within ``cutoff`` A dRMSD of one another (average linkage) are one
pose; a pose holding less than ``min_population`` of the frames, or fewer
than two of them, is left out of the list and its frames are labelled -1.
Each pose is reported by its medoid -- the member with the smallest mean
distance to the others -- so what comes back is always a frame that was
simulated.

### `boonza.repartition_hydrogen_masses(system: 'System', selection: 'str' = 'not water', mass: 'float' = 3.024, repartition: 'bool' = True) -> 'System'`

Set the mass of the hydrogens in ``selection`` (msys ``dms-hmr``).

With ``repartition`` the added mass is taken from the heavy atom each
hydrogen is bonded to, so the total mass is unchanged (hydrogen mass
repartitioning, for 4 fs time steps); without it only the hydrogens
change (for example deuterium, 2.014).

### `boonza.settled(values, min_frames: 'int' = 20) -> 'int'`

The frame a time series settles at: where to start to keep the most signal.

Every start is scored by how many independent samples it leaves --
remaining frames over :attr:`BlockAverage.statistical_inefficiency` -- and
the best is returned.  Discarding too little leaves the drift in; too
much throws away sampling, and this trades the two off rather than
guessing a percentage (Chodera 2016).  A series shorter than
``min_frames``, or one with no drift to speak of, settles at 0.

### `boonza.similarity(a, b) -> 'float'`

How alike two fingerprints are: 1 the same residues to the same degree, 0 none.

The cosine of the two, which asks about the pattern rather than how
deeply either sits -- a small fragment in a pocket and a large one
reaching further into it are alike here if they touch the same residues.

### `boonza.similarity_matrix(values) -> 'np.ndarray'`

Every fingerprint against every other, as cosines.

### `boonza.site_interactions(system, runs, found, site: 'int', ligand: 'str' = 'not (polymer or water or ions) and noh', protein: 'str' = 'protein and noh', center: 'float' = 4.0, width: 'float' = 1.0, periodic: 'bool' = True) -> 'Interactions'`

One fingerprint per ligand that visits ``site``: what each of them touches there.

Rows are ``(run, copy)`` rather than frames, each the average over that
copy's frames in the site.  The columns are the same residues for every
row, so two rows can be compared however unlike the two molecules are --
which is the question a pose cannot answer.

### `boonza.site_pocket(system, runs, found: 'SiteSet', k: 'int', protein: 'str' = 'protein and name CA', ligand: 'str' = 'not (polymer or water or ions) and noh', cutoff: 'float' = 5.0, share: 'float' = 0.5, periodic: 'bool' = True) -> 'np.ndarray'`

The atoms a site is made of: those the ligand touches in ``share`` of its frames.

A pocket from one frame is one frame's opinion.  This counts over every
frame assigned to the site, across runs and copies, so an atom earns its
place by being there for the ligand rather than by happening to be close
when the reference was taken.  Hand the result to :func:`boonza.poses` as
``pocket=`` and the pose level stops depending on a reference at all.

### `boonza.site_score(site, maps, weights=(0.0733, 0.6688, -0.2)) -> 'tuple[float, float]'`

``(score, philicity)`` of a site's pocket, in SiteMap's shape.

``a sqrt(n) + b enclosure + c philicity`` over the pocket's cells, its
burial and the polar share of the features in it.  Pass ``DSCORE`` for the
druggability weighting instead.

### `boonza.sites(system, runs=None, reference=None, ligand: 'str' = 'not (polymer or water or ions) and noh', align: 'str' = 'protein and name CA', spacing: 'float' = 1.0, enrichment: 'float' = 20.0, periodic: 'bool' = True, pocket_protein: 'str | None' = None, rank: 'str' = 'occupied', radius: 'str | None' = 'sigma', buried: 'float' = 0.4, min_volume: 'float' = 20.0, shell: 'str' = 'center', glue: 'str | None' = None) -> 'SiteSet'`

Where the ligand is found across ``runs``, most occupied first.

``runs`` is one trajectory (or array of frames) or a list of them; each is
treated as independent evidence, and a site visited by several runs is a
claim several simulations agree on.  A site is a connected group of grid
cells the ligand visits at least ``enrichment`` times more often than
bulk solvent would explain; everything else is bulk, and is labelled -1
rather than forced into a site.

``rank`` orders what is found: ``"occupied"`` (the default) by dwell, the share
of the frames something is there; ``"pocket"`` by how much room the pocket has
and how enclosed it is; ``"agreement"`` by how many copies chose it;
``"burial"`` by enclosure alone.  Dwell is what the run measured, and it can
mislead: a sticky patch of surface holds something for most of a run without
being anywhere a ligand could sit, which is what ``"pocket"`` is there to ask.

Each frame is read with the molecules ``align`` is in made whole and put
together across the box before it is superposed (:class:`Together`), and the
reference likewise: a receptor of several chains is otherwise in several
periodic images, and a fit on those measures every site against a protein
that is not one.  ``glue`` names what is kept together instead, where it is more
than ``align`` reaches: a fit on one domain of a receptor whose other chains
should still come along.

The result carries ``drift``: how far each frame's ``align`` atoms end up from
the reference's once superposed.  Every site and every pocket is measured in
the reference's frame, so a protein that changes shape measures its pockets
against a shape the run no longer has.

``radius`` is what the occupancy map a pocket is cut from is made of:

* ``"point"`` -- the molecule as one point, its own centre;
* ``"beads"`` -- every bead as a point, the cell its centre fell in;
* ``"sigma"`` -- every bead as a sphere of half the sigma of its own
  nonbonded term, so the map is the room the molecule took up;
* ``"rmin"`` -- the same with half of 2**(1/6) sigma, where that potential is
  deepest.

The three say what a molecule is: a position, a set of positions, or a volume.
A dipeptide has twice the beads of a single residue, so the choice matters
more for the one than the other.

``shell`` is what a pocket's near edge is, and ``"none"`` is no near edge: it
keeps every enriched cell within 6 A of the protein, however close, because a
cell's counts are evidence that a probe was there and the protein is measured
in one structure out of a run that moved.  It keeps sampling the other two
discard -- over 181 coarse-grained runs the best of the three by ligand
coverage, top-1 54 against 51 -- and merges pockets that a thin wall of
protein separates, which makes it the worst by DCA, top-1 45 against 50, and
takes the median pocket from 48 to 58 cubic angstroms.

Otherwise ``shell`` is what the near edge is measured from.  ``"center"``, the
default, keeps it 2 A from the nearest particle's center; ``"surface"`` keeps
it clear of that particle's van der Waals surface instead, by the force
field's own sizes, which is the only way to keep a pocket out of a bead:
2 A from a center is 0.2 A inside a Martini bead.  It is off by default
because the two measures of a hit disagree about it: over 181 coarse-grained
runs it costs ligand coverage (top-1 51 to 48, oracle 77 to 73) and gains DCA
(top-1 50 to 54).  It does not move a pocket's center but shaves the
wall-facing cells a ligand's atoms lie against, which is what coverage counts
and DCA does not.  It takes the pocket volume inside the protein, 4.0% of it
over those runs, to none.
It also needs the sizes to exist, and they are in the force field: a system
loaded without its nonbonded tables falls back on its elements, which is a
heavy atom's 1.7 A where a Martini bead reaches 2.35.  The command line
reads them for you; :func:`boonza.load` without ``without_tables=True``
does the same for a system of your own.

With ``pocket_protein`` a site has to have a pocket to be reported at all: a
place the ligand gathered but that the protein does not enclose is bulk
gathering by chance, and there are many of those.  Without one, nothing can
be measured against, and every site is returned.

``buried`` is how enclosed a pocket has to be, 0 being open water and 1 shut
in, and ``min_volume`` the smallest one worth reporting in cubic angstroms.
Between them they decide what is a pocket rather than a dent, and so how long
a list of them a run comes back with -- which is what a hit has to be found
in.

### `boonza.solvate(solute: 'System', solvent=None, box=None, thickness: 'float' = 5.0, min_solute_dist: 'float' = 2.4, min_solvent_dist: 'float' = 1.0, solvent_selection: 'str' = 'oxygen', center_selection: 'str' = 'all', remove_buried: 'bool' = False) -> 'System'`

Tile a solvent box around ``solute`` and remove overlaps (msys ``dms-solvate``).

``remove_buried`` also drops solvent that ends up in a hydrophobic void
(between lipid tails, say), by :func:`remove_buried_water`.

``box``: the box edge lengths (one value or three, Å); by default a cube
of the solute's largest extent plus ``thickness`` on each side.  The
solute is first centered on ``center_selection`` ("none" to skip).
``solvent``: a System or file with a periodic cell (default: the
bundled TIP3P box).  Solvent molecules are removed when a
``solvent_selection`` atom is within ``min_solute_dist`` of the solute
(periodically), when their center lies outside the box, or when any of
their atoms is within ``min_solvent_dist`` of a periodic image of the
solvent.  Water chains are named W1, W2, ... with residues numbered from 1.

### `boonza.summarize(system, focus=None, cutoff: 'float' = 4.0, max_items: 'int' = 20, title: 'str | None' = None) -> 'Summary'`

A text summary of ``system`` (see the module docstring).

``focus``: a selection (string, indices or AtomSel) to describe in
detail: its surroundings within ``cutoff`` Å, bonds, polar contacts and
burial.  ``max_items`` caps every list; longer lists say how many more.

### `boonza.symmetry_rmsd(mobile, reference, atoms=None, reference_atoms=None, positions=None, superpose: 'bool' = False, heavy_only: 'bool' = True, bond_orders: 'bool' = False, max_isomorphisms: 'int' = 100000) -> 'SymmetryRMSD'`

Smallest RMSD (Å) over atom mappings that preserve elements and bonds.

``atoms`` selects the molecule in ``mobile`` (default: every atom) and
``reference_atoms`` in ``reference`` (default: the same selection).
``positions``: mobile coordinates to use instead of ``mobile.positions``:
one frame, an (nframes, natoms, 3) array, a Frames block or a Trajectory
(one RMSD per frame; trajectories are read chunk by chunk).
``superpose=False`` (default) compares coordinates as they are, as for a
docked pose in the protein frame; ``superpose=True`` fits each mapping
first (the RMSD between conformers).  ``heavy_only`` drops hydrogens and
pseudo particles.  ``bond_orders=True`` also requires bond orders to match.
Connectivity alone is the default, as in most docking benchmarks: with
Kekulé bond orders a flipped phenyl ring or a carboxylate's two oxygens
would no longer count as equivalent.

### `boonza.topological_distances(system, atoms=None, targets=None, max_distance=None) -> 'np.ndarray'`

Bonds along the shortest bond path, shape (len(atoms), len(targets)).

``atoms`` and ``targets`` are indices, AtomSels or selection strings
(``targets`` defaults to ``atoms``, ``atoms`` to every atom).  -1 marks
pairs that are not connected, or farther apart than ``max_distance``.

### `boonza.view(system, atoms=None, positions=None, style: 'str' = 'auto', width: 'int' = 640, height: 'int' = 480, water: 'bool' = False, background: 'str' = 'white', interval: 'int' = 100) -> 'MoleculeView'`

A notebook view of ``atoms`` (default all), displayed with 3Dmol.js.

``style="auto"`` draws polymers as cartoons, other molecules as sticks,
ions as spheres and hides water (``water=True`` shows it as lines);
"cartoon", "sticks", "lines" and "spheres" apply to everything.
``positions``: one frame or several ((nframes, natoms, 3) or Frames),
animated ``interval`` ms apart.

### `boonza.viparr`

### `boonza.wanted(spots, center, within: 'float' = 6.0) -> 'list[Hotspot]'`

The hotspots near a place, most agreed-upon first: what that pocket asks for.

### `boonza.write_forcefield(ff: 'ViparrForcefield', directory) -> 'Path'`

Write ``ff`` as a viparr force-field directory: ``rules`` (left out
for a patch without rules), ``templates`` and one file per parameter
table, which :func:`load_forcefield` and viparr read back.

### `boonza.write_hotspots(path, spots) -> 'None'`

Write the hotspots as pseudo-atoms: one per peak, named for what it wants.

``DON``, ``ACC``, ``ARO``, ``HYD``, ``CAT``, ``ANI``, with the enrichment
in the B-factor column and the tolerance radius as the occupancy, so a
viewer can size and colour them without being told anything else.

### `boonza.write_viewer_scripts(directory, sites, level: 'float' = 50.0, structure=None) -> 'list[Path]'`

Write ``sites.pml``, ``sites.tcl``, ``sites.cxc`` (ChimeraX) and ``sites.pdb`` beside
the maps, and with ``structure`` (the System the sites are measured in, as it should be
drawn) that structure and ``sites.py`` (a boonza view script); return what was written.

``sites.pdb`` is one atom per site at its pocket's centre (the centre sites.csv gives
and DCA is measured from), residue number its rank and B-factor the share of frames
it is occupied, for the viewers that draw a site as an atom: ChimeraX and boonza view.
The structure is written as ``structure.mae`` (``.pdb`` without bonds), in the frame
the maps are in, so the folder can be looked at without the run.

They load each pocket as a solid surface, the enrichment maps as isosurfaces
at ``level`` times bulk, each feature map beside them (switched off, to turn
on one at a time), the hotspots as spheres, and a marker at every site's
centre.  ``source <dir>/sites.tcl`` in VMD, ``@<dir>/sites.pml`` in PyMOL -- a
session set up by vizard or pizard in either case, since neither viewer reads
a bead file on its own.

A script names its files relative to itself and finds itself when it runs --
PyMOL sets ``__script__``, and Tcl's ``info script`` is the path being
sourced -- so the directory can be moved, or copied off the machine the
analysis ran on, and the scripts still work.  Written in full they would name
a cluster's filesystem and break on the way home, which is the usual way to
read them.

Where a viewer does not say which script it is running (VMD's ``-e``, as
against ``source``), the files are looked for in the working directory, so
running from the directory itself always works.
