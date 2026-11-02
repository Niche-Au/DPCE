#!/usr/bin/env python
"""The one thing a caller needs to import.

    import dpce

    dp = dpce.DPCE("models/graph-compress.pb")     # products are built if they are absent
    system = dp.createSystem(pdb.topology)         # same signature as the stock model
    sim = Simulation(pdb.topology, system, integ, Platform.getPlatformByName("CUDA"))
    sim.step(100000)

or, for analysis rather than dynamics:

    E, F, V = dp.eval(coords, box, atypes)         # coords/box in Angstrom, E/F/V in eV

Everything the engine needs is derived from the model path, so nothing here has to be
configured per run and nothing is written outside the package unless it is asked for.

**Units.** `eval` follows `DeepPot.eval`: coordinates and box in Angstrom, energy in eV,
forces in eV/Angstrom, virial in eV.  OpenMM users never see these -- OpenMM supplies
its own units and the adapter converts.

**Which engine actually runs.** Loading this module does not replace anything by itself.
The adapter is registered under the same kernel name as `OpenMMDeepmdPlugin`'s, and the
platform hands out the most recently registered one, so the stock plugin has to be
imported first (it is, by `_load_adapter`) and the adapter second.  A run that shows no
`[dpce-ir] path=` line in its log is running the stock engine.
"""
import json
import os
import sys
import time

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ir import products as P                                    # noqa: E402
from ir.paths import (ADAPTER_LIB, GRAPHS, ROOT,               # noqa: E402
                      STANDALONE_LIB, pdb_path, write_atomic)

__all__ = ["DPCE", "load", "available"]

_LOADED = [False]


def _register_model(model):
    """Accept a tag ('graph-compress') or a path, and return (tag, path).

    A path outside models/ is added to the registry rather than rejected: the export
    tools look models up by tag, and a caller who has a .pb somewhere else should not
    have to copy it first.  The tag is the file's stem either way.
    """
    if os.path.sep in model or model.endswith(".pb"):
        path = os.path.abspath(model)
        if not os.path.isfile(path):
            raise IOError("no such model file: %s" % path)
        tag = os.path.splitext(os.path.basename(path))[0]
        GRAPHS[tag] = path
        return tag, path
    if model not in GRAPHS:
        raise KeyError("no model '%s' in %s (found: %s)"
                       % (model, os.path.join(ROOT, "models"),
                          ", ".join(sorted(GRAPHS)) or "nothing"))
    return model, GRAPHS[model]


def available():
    """Tags of the models sitting in models/."""
    return sorted(GRAPHS)


def _resolve_pdb(pdb):
    """Kept as a thin alias: the rule lives in ir.paths now, so the Python entry point
    and the command-line exporter cannot disagree about which structure is in use --
    which they did, and the exporter's half had no check at all."""
    from ir.paths import resolve_structure
    return resolve_structure(pdb)


def topology_to_pdb_text(topology):
    """A minimal PDB describing a topology, as text.

    The export reads exactly two things from a structure: how many atoms there are, and
    what element each one is.  A topology knows both, and knows them better -- it is what
    the simulation will actually run.  Writing them out is what lets a caller who only
    ever had a topology (which is every caller of the stock class) use this engine
    without being asked for a file they do not have.

    Coordinates are left at the origin.  Nothing downstream reads them, and inventing
    plausible ones would be worse than obviously-placeholder ones.  The element column is
    filled from the topology's own elements, which is the part that matters: a PDB whose
    element column is blank is the reason `read_pdb` once handed the export an empty
    element name.

    A pure function returning text, deliberately: the caller decides where it goes, and
    the name it goes under is derived from this text.  See `write_complete`.
    """
    out = ["REMARK   generated from an OpenMM Topology; coordinates are placeholders\n",
           "CRYST1%9.3f%9.3f%9.3f%7.2f%7.2f%7.2f P 1           1\n"
           % (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)]
    for i, atom in enumerate(topology.atoms(), 1):
        el = atom.element.symbol if atom.element is not None else atom.name[:1]
        res = atom.residue
        out.append("ATOM  %5d %-4s%1s%3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n"
                   % (i, atom.name[:4], " ", (res.name or "UNK")[:3],
                      (res.chain.id or "A")[:1], res.index + 1,
                      0.0, 0.0, 0.0, 1.00, 0.00, el[:2]))
    out.append("END\n")
    return "".join(out)


# The one implementation lives in ir.paths, so every writer that targets a path another
# process may be reading shares it.  This alias keeps the name readable at the call site;
# `write_complete` is what the placeholder-structure code below reads as.
write_complete = write_atomic


def _inherit_box(topology, system):
    """Give a freshly built System the cell its topology already describes.

    OpenMM's System starts as a 2 nm rectangular cube.  Handing a triclinic cell to a
    Context afterwards either raises ("The box shape has changed from rectangular to
    triclinic") -- if the caller did remember to announce the shape -- or, when they set
    only the context's box, leaves the dynamics (and every position returned by
    `getState(enforcePeriodicBox=True)`) in an orthogonal a x b x c cell while the PDB
    still records a triclinic CRYST1.  That is a wrong simulation with no warning, and
    the final structure is the first place it shows.

    The stock class does not do this either, so every drop-in script has had to write the
    same two lines.  Doing it here is a no-op for a topology with no cell, and for an
    orthogonal cell it sets exactly what the caller would have set; an explicit
    `setDefaultPeriodicBoxVectors()` afterwards still wins.
    """
    try:
        bv = topology.getPeriodicBoxVectors()
    except Exception:
        return system
    if bv is None:
        return system
    # Some OpenMM versions return a plain tuple of Vec3 in nanometres; this one returns a
    # Quantity wrapping that tuple, whose Vec3 components are themselves Quantities.
    # `setDefaultPeriodicBoxVectors` wants bare Vec3 in nm, so strip the unit when there
    # is one -- observed on 8.5.2, and the reason this helper is not a one-liner.
    try:
        from openmm.unit import nanometer
        bv = bv.value_in_unit(nanometer)
    except AttributeError:
        pass
    system.setDefaultPeriodicBoxVectors(bv[0], bv[1], bv[2])
    return system


def wrap_molecules(topology, positions, box_vectors=None):
    """Put every molecule wholly inside the cell, without splitting any of them.

    `getState(enforcePeriodicBox=True)` moves each atom on its own.  For a triclinic cell
    it reduces every Cartesian axis using the box's diagonal entries, so the atoms end up
    in an `a x b*sin(gamma) x c_z` prism rather than the parallelepiped CRYST1 describes
    -- and any molecule straddling a face comes out divided between the two sides.  Both
    results are lattice images, so neither is physically wrong; both look wrong in a
    viewer, and the box no longer resembles the one the file declares.

    This moves each molecule as a unit by a whole number of lattice vectors, picking the
    image that puts all of its atoms inside `[0, 1)` when such an image exists.  When
    none does -- a molecule whose centre sits on a face has that property for every
    lattice image, because the shift moves all of them by a whole cell -- the molecule is
    centred instead.  It stays whole either way; the atoms that cross a face are the same
    ones that cross it in any ordinary periodic structure, which is what `pbc wrap` in a
    viewer is for.

    Molecules are the connected components of the topology's bond graph when it has one,
    and residues when it does not.  Water files carry no bonds and one residue per
    molecule, so the two rules agree there.

    positions may carry units (what `getState` returns) or be a bare array in nanometres;
    the return has the same form.  Nothing is written and no file is touched.
    """
    import numpy as np
    from openmm import unit

    if box_vectors is None:
        box_vectors = topology.getPeriodicBoxVectors()
        if box_vectors is None:
            raise ValueError("wrap_molecules: this topology has no periodic box")
    if hasattr(box_vectors, "value_in_unit"):
        box_vectors = box_vectors.value_in_unit(unit.nanometer)
    box = np.array([[float(v[i]) for i in range(3)] for v in box_vectors])

    carries_unit = hasattr(positions, "value_in_unit")
    if carries_unit:
        pos = np.asarray(positions.value_in_unit(unit.nanometer), dtype=float)
    else:
        pos = np.asarray(positions, dtype=float)

    frac = pos @ np.linalg.inv(box)

    # Molecules = connected components of the bond graph when the topology carries one,
    # otherwise residues.  A water file has no CONECT records and one residue per
    # molecule, so both answers agree there; a system with real bonds must use them, or
    # every residue of a chain would be moved on its own and the chain would be torn.
    if list(topology.bonds()):
        parent = list(range(topology.getNumAtoms()))

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for bond in topology.bonds():
            ra, rb = root(bond[0].index), root(bond[1].index)
            if ra != rb:
                parent[ra] = rb
        groups = {}
        for i in range(topology.getNumAtoms()):
            groups.setdefault(root(i), []).append(i)
        molecules = list(groups.values())
    else:
        by_residue = {}
        for atom in topology.atoms():
            by_residue.setdefault(atom.residue.index, []).append(atom.index)
        molecules = list(by_residue.values())

    for atoms in molecules:
        idx = np.asarray(atoms, dtype=int)
        # A molecule that arrives already split -- the usual case after
        # enforcePeriodicBox=True -- has its atoms a whole cell apart in fractional
        # terms.  Fold it back together relative to its first atom first; otherwise
        # every candidate image looks like it straddles and nothing is repaired.
        mol = frac[idx]
        mol = mol - np.round(mol - mol[0])
        # An integer shift s has to satisfy  s >= -f_i  and  s < 1 - f_i  for every atom.
        lo = (-mol).max(axis=0)
        hi = (1.0 - mol).min(axis=0)
        shift = np.ceil(lo - 1e-9)
        if not np.all(shift <= hi + 1e-9):
            # No lattice image fits entirely inside -- a molecule whose centre sits on a
            # face has that property for every image, because a lattice shift moves all
            # of them by a whole cell.  Centre it instead; the molecule stays whole and
            # the few atoms that cross a face are the same ones that cross it in an
            # ordinary periodic structure.
            shift = -np.floor(mol.mean(axis=0))
        frac[idx] = mol + shift

    out = frac @ box
    return (out * unit.nanometer) if carries_unit else out


def _install_pdb_wrap():
    """Make `PDBFile.writeFile` keep molecules whole inside the cell the file declares.

    A script writes its final structure the usual way:

        st = context.getState(getPositions=True, enforcePeriodicBox=True)
        PDBFile.writeFile(topology, st.getPositions(), open(path, "w"))

    and gets the `a x b*sin(gamma) x c_z` prism instead of the triclinic cell, plus
    molecules divided at the faces.  The caller asked for "inside the box"; this makes
    the box the one the file actually records.

    Installed when this module is imported *after* `openmm.app`, which is the order every
    script using the engine already has (`from openmm.app import *` comes first).  A
    process that never imports openmm -- the export driver, which must stay free of it --
    is not touched.
    """
    try:
        from openmm.app import PDBFile
    except Exception:
        return
    if getattr(PDBFile.writeFile, "_dpce_molecule_wrap", False):
        return
    original = PDBFile.writeFile

    def writeFile(topology, positions, file=None, keepIds=False,
                  extraParticleIdentifier="EP"):
        if topology.getPeriodicBoxVectors() is not None:
            try:
                positions = wrap_molecules(topology, positions)
            except Exception:
                pass          # a structure we cannot group is written as given
        if file is None:
            file = sys.stdout
        return original(topology, positions, file, keepIds, extraParticleIdentifier)

    writeFile._dpce_molecule_wrap = True
    PDBFile.writeFile = staticmethod(writeFile)


def _to_caller_order(x, order):
    """Engine (type-grouped) order -> the order the caller passed.

    `eval` sorts the coordinates by type before handing them to the engine, because the
    descriptor gathers by type and the plan was built in that order.  Everything the
    engine hands back -- forces, and the descriptor matrix -- is therefore in *that*
    order, and putting it back is part of the contract, not a courtesy.

    It was left out.  `order` was computed and used only to permute the input, so the
    returned F and D were right in shape, right in value, and attached to the wrong
    atoms.  Nothing downstream could tell: comparing those forces against a reference
    gives a large number that reads as a physics disagreement, and `max|F|`, the
    temperature and the energy are all unchanged by a permutation.  That is why it
    survived four rounds of testing that included real MD -- every criterion in the
    battery was permutation-invariant, and none of them asked whether F[i] was the force
    on the atom at index i.

    `order[i]` is the caller's index of the atom the engine holds at position i, so
    `out[order] = x` is the inverse.
    """
    if order is None:
        return x
    import numpy as np
    out = np.empty_like(x)
    out[order] = x
    return out


def _load_adapter(adapter=None, standalone=True):
    """Load the engine, over the stock plugin or on its own.

    `standalone` uses the library that carries this package's own Force, so the stock
    plugin -- and with it the whole TensorFlow C++ runtime -- is never loaded.  That is
    the difference between "the products do not need TensorFlow" and "the machine does
    not need TensorFlow", and it is why this is the default.

    The non-standalone path needs the stock plugin present and imported first: OpenMM
    hands out the most recently registered factory for a given kernel name, so the
    override has to be registered after the thing it overrides.
    """
    if _LOADED[0] is not False:
        if _LOADED[0] != ("standalone" if standalone else "override"):
            raise RuntimeError("an engine is already loaded into this process (%s); a "
                               "process loads one, because both register a kernel "
                               "factory and OpenMM has no way to unregister one"
                               % _LOADED[0])
        return
    from openmm import Platform
    lib = os.path.abspath(adapter or (STANDALONE_LIB if standalone else ADAPTER_LIB))
    if not os.path.isfile(lib):
        raise IOError("the engine is not built: %s\n  run:  bash scripts/build_all.sh"
                      % lib)

    # Bring torch's CUDA layer up before the engine loads an AOTI package into it.  The
    # AOTI runner creates its device buffers at load time; if torch has not been brought
    # up, those buffers are unusable and the first force evaluation fails with an
    # "invalid resource handle" that names neither torch nor the step that needed it.
    #
    # Which call is needed was measured, not assumed:
    #     torch.cuda.init()                              -> still fails
    #     torch.cuda.init() + torch.cuda.current_stream() -> works
    # `init()` alone brings up the device table but not the stream cache, and it is the
    # stream the AOTI runner reaches for.  A real allocation also works but is not
    # necessary.  Doing it from C++ inside the engine was also tried: by then OpenMM is
    # building its Context and the binding does not stick, so it has to happen here,
    # before the library is loaded.
    #
    # The stock-plugin override never hit any of this: TensorFlow had already brought
    # CUDA up by the time the engine ran.  That is why the standalone path is where the
    # problem surfaced.
    # Broad `except`, deliberately.  This is a best-effort convenience, and a torch that
    # cannot be imported here does not mean the run cannot proceed -- it means it will
    # fail later, in the engine, with a message about libtorch.  Catching only
    # ImportError is not enough: a torch whose shared libraries are missing raises
    # OSError from deep inside its own __init__ (libmkl_intel_lp64.so.3, on the machine
    # this was written on), and letting that escape turned a would-be warning into a
    # hard failure of every path including the ones that never touch torch.
    try:
        import torch
        if torch.cuda.is_available():
            # Select the device FIRST.  The stream that gets materialised is the current
            # device's, and if that is not the device the Context will run on, the AOTI
            # buffers end up bound to the wrong one and the first forward fails with
            # "invalid resource handle" -- which is what a multi-GPU job list hit the
            # first time it put a job on GPU 1.
            try:
                torch.cuda.set_device(int(os.environ.get("DPCE_GPU") or 0))
            except (TypeError, ValueError):
                pass
            torch.cuda.init()
            torch.cuda.current_stream()
    except Exception:
        pass

    # Tell the adapter where the products are, in the one case where it cannot work that
    # out for itself.
    #
    # The adapter looks beside the model -- `dir_of(graph)/../products` -- while the
    # Python side writes to `<package>/products`.  Those are the same directory exactly
    # when the model sits in `<package>/models/`, which is the usual case and the only
    # one that had ever been exercised.  A model anywhere else produced
    # "no products directory <somewhere>/../products", naming a directory that was never
    # going to exist, at the moment a Context was created -- while the products sat
    # correctly built in the package, having just been exported there.
    #
    # Setting this makes the two agree for every model path, which is what lets "the
    # file can live anywhere" be true rather than nearly true.  Only when the caller has
    # not set it: an explicit DPCE_PRODUCTS is a relocation, and it outranks this.
    if not os.environ.get("DPCE_PRODUCTS"):
        os.environ["DPCE_PRODUCTS"] = P.products_root()

    if not standalone:
        import OpenMMDeepmdPlugin                              # noqa: F401
    Platform.loadPluginLibrary(lib)
    _LOADED[0] = "standalone" if standalone else "override"


class DPCE(object):
    """One model, ready to run.

    Construction does three things: locate the model, make sure a complete set of
    products exists for it (building them if not), and load the adapter into OpenMM.
    The first of those is where the work is -- see `tools/export_products.py` for what
    "complete" means and why the directory is named the way it is.
    """

    def __init__(self, model, pdb=None, root=None, force=False, adapter=None,
                 export=True, no_aoti=False, standalone=True):
        self.tag, self.model_path = _register_model(model)
        self.root = root or P.products_root()
        # A structure is one way to say how big the system is, not the only way: the
        # topology handed to createSystem() says the same thing, and says it
        # authoritatively.  So it is optional here and the work is deferred until one of
        # them arrives -- see _ensure_products.  Requiring it would break the drop-in
        # case outright, because a script written against the stock class never passes
        # one: that class reads the atom count out of the model and needs no structure.
        self.pdb = os.path.abspath(pdb) if pdb else None
        if self.pdb and not os.path.isfile(self.pdb):
            raise IOError("no such structure: %s" % self.pdb)
        self.dir = None
        self.manifest = None
        self.reused = None
        self._chain = None

        self._export_kw = dict(root=self.root, force=force, no_aoti=no_aoti)
        if export and self.pdb:
            self._ensure_products(self.pdb)
        self.standalone = standalone
        # nm -> model length unit, model force unit -> kJ/mol/nm, model energy unit ->
        # kJ/mol.  DeePMD's values, and what the stock plugin's own examples pass.  Kept
        # settable because the stock class takes them from the caller, and a drop-in that
        # silently ignored a different setting would be worse than one that refuses.
        self.coeffs = (10.0, 964.8792534459, 96.48792534459)
        _load_adapter(adapter, standalone)

    def setUnitTransformCoefficients(self, coord, force, energy):
        """Same name and meaning as the stock class's method."""
        self.coeffs = (float(coord), float(force), float(energy))

    # -- producing, once we know what size the system is -------------------------------

    def _ensure_products(self, pdb=None):
        """Build the products if they are not built yet.  Idempotent.

        Called from whichever of the two arrives first -- an explicit structure, or a
        topology -- because until one of them does, the atom count is unknown and the
        products cannot even be named.
        """
        if self.dir is not None:
            return self.dir
        from tools.export_products import export
        self.dir, self.manifest, self.reused = export(self.tag, pdb=pdb, **self._export_kw)
        P.mark_used(self.dir)
        P.enforce_lru()
        return self.dir

    def _products_for(self, topology):
        """Products sized for this topology, generating a structure if none was given."""
        if self.dir is None and not self.pdb:
            # The name says what the file is and when it was made, in that order of
            # importance: which system, how many atoms, and a timestamp.  Nothing in it
            # is a hash.  A name is for a person reading a directory listing; the
            # fingerprint that decides whether products may be reused is a *value* in
            # manifest.json, where a machine reads it and nobody has to.
            #
            # The timestamp is what makes the name unique, and that is the whole reason
            # this file no longer collides: two jobs, one tag, one atom count, neither
            # given a structure, get a name each instead of taking turns on one path.  It
            # also means no reuse question arises -- there is nothing already there to
            # decide about.
            text = topology_to_pdb_text(topology)
            gen = os.path.join(self.root, ".inputs",
                               "%s.n%d.%s.%d.pdb"
                               % (self.tag, topology.getNumAtoms(),
                                  time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
            self.pdb = write_complete(gen, text)
            generated = True
        else:
            generated = False
        # `pdb` is passed positionally to _ensure_products and must not also be in
        # _export_kw, which carries the caller's export options.
        out = self._ensure_products(self.pdb)
        if generated:
            # One call, one structure, and the name carries a timestamp and a pid so
            # nothing will ever ask for it again.  Delete it once the products that
            # needed it exist, or products/.inputs becomes an archive of every run.
            # A failed export keeps the file, which is the case where it is useful.
            try:
                os.unlink(self.pdb)
            except OSError:
                pass
            self.pdb = None
        return out

    # -- derived facts ---------------------------------------------------------------

    @property
    def natoms(self):
        return int(self.manifest["natoms"]) if self.manifest else None

    @property
    def type_map(self):
        return list(self.manifest["type_map"]) if self.manifest else None

    def files(self):
        """The names of everything in the products directory."""
        return sorted(os.listdir(self.dir)) if self.dir else []

    # -- dynamics ---------------------------------------------------------------------

    def model(self):
        """The stock `DeepPotentialModel`, identical to the one a caller would build.

        Exposed because some callers need it for things this class does not wrap --
        inspecting the graph, changing the transform coefficients -- and there is no
        reason to hide it.  The engine does not depend on it; the force computation runs
        through the adapter either way.
        """
        from OpenMMDeepmdPlugin import DeepPotentialModel
        m = DeepPotentialModel(self.model_path)
        m.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
        return m

    @staticmethod
    def structure(path, workdir=None):
        """Load a structure the way the engine expects it.

        Worth using instead of `PDBFile` directly.  OpenMM keys atoms by name inside a
        residue and drops the second of any pair that shares one, so an ordinary file
        whose two hydrogens are both `H` arrives 432 atoms short -- with a warning, no
        error, and every number afterwards wrong.  This goes through the normalising
        loader, which renames the collisions (`H`,`H` -> `H1`,`H2`) and then checks the
        count against the file itself.
        """
        from tools.pdb_io import load_pdb
        pdb, natoms = load_pdb(path, workdir=workdir, quiet=False)
        return pdb

    def createSystem(self, topology, particleNameLabeler="element"):
        """A System carrying this engine's force.  Drop-in for the stock method.

        In standalone mode this does the same three things the stock plugin does --
        one particle per atom with its mass, one type name per particle, then the force
        -- but the last step is a call into the engine's own library, because the Force
        is a C++ object with no Python constructor.

        The particle order here is the topology's, which for a water file interleaves
        types.  That is fine and expected: grouping by type is the engine's business and
        it happens inside the Force, once.
        """
        import ctypes
        import openmm

        # This is where the system's size becomes known, so it is where the products get
        # built when the caller never supplied a structure.  A script written against the
        # stock class calls createSystem and nothing else, and it should not have to
        # learn a new argument to keep working.
        self._products_for(topology)

        # The topology has to describe the same system the products were built for.  It
        # usually does; when it does not, the cause is almost always the caller's PDB
        # having been read with `PDBFile` directly, which silently drops atoms that share
        # a name inside a residue.  Left unchecked that surfaces deep in the engine as
        # "no products for natoms=864" followed by an attempt at a path that never
        # existed -- an error about the wrong thing entirely.  Checked here, where the
        # explanation and the remedy fit in one message.
        got = topology.getNumAtoms()
        if got != self.natoms:
            raise ValueError(
                "the topology has %d atoms but these products are for %d.\n"
                "  If the structure came from a PDB whose atoms share a name inside a "
                "residue (two hydrogens both called 'H' is the usual case), OpenMM's "
                "PDBFile dropped some of them without erroring.\n"
                "  Load it with dpce.DPCE.structure(path) instead of PDBFile(path), or "
                "normalise the file once with tools/normalize_pdb.py, then rebuild the "
                "products for that structure." % (got, self.natoms))

        if not self.standalone:
            return _inherit_box(
                topology, self.model().createSystem(
                    topology, particleNameLabeler=particleNameLabeler))

        sys = openmm.System()
        names = []
        for atom in topology.atoms():
            t = (atom.element.symbol if particleNameLabeler == "element" else atom.name)
            names.append(t)
            sys.addParticle(atom.element.mass)

        lib = ctypes.CDLL(STANDALONE_LIB)
        lib.dpce_attach_force.restype = ctypes.c_int
        lib.dpce_attach_force.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_char_p, ctypes.c_int]
        err = ctypes.create_string_buffer(512)
        rc = lib.dpce_attach_force(
            ctypes.c_void_p(int(sys.this)),
            self.model_path.encode("utf-8"),
            ",".join(names).encode("utf-8"),
            ",".join(self.type_map).encode("utf-8"),
            self.coeffs[0], self.coeffs[1], self.coeffs[2],
            err, len(err))
        if rc != 0:
            raise RuntimeError("could not attach the engine's force: %s"
                               % err.value.decode("utf-8", "replace"))
        return _inherit_box(topology, sys)

    # -- analysis ---------------------------------------------------------------------

    def close(self):
        """Release the device buffers this object is holding.

        The chain owns the descriptor module's memory (see `ir.torch_chain`), so an object
        that is dropped without this keeps it until the process exits.  Called by
        `__del__`, and worth calling explicitly in a loop that builds many.
        """
        ch = getattr(self, "_chain", None)
        self._chain = None
        if ch is not None:
            ch.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _torch_chain(self):
        """The descriptor + fitting net, for evaluating configurations without OpenMM.

        Built lazily and kept: it allocates device buffers, so rebuilding it per call
        would cost more than the evaluation.  Which artifact to load is read from
        `runtime.json` rather than guessed, so a directory produced by an older export
        still works.
        """
        if self._chain is not None:
            return self._chain
        from ir.torch_backend import load_ir_package
        from ir.torch_chain import TorchChain, engine_dtype

        ir, T = load_ir_package(self.dir)
        g = ir["geometry"]
        rt = json.load(open(os.path.join(self.dir, "runtime.json")))
        fit = rt.get("fitting")
        fit_path = os.path.join(self.dir, fit) if fit else None
        if fit_path and not os.path.isfile(fit_path):
            fit_path = None
        # CUDA Graph capture is only worth having with an AOTI package to replay; on a
        # traced artifact it is not permitted at all for some models.
        graph = bool(fit_path and fit_path.endswith(".pt2"))
        import numpy as np
        atypes = np.asarray(
            np.frombuffer(open(os.path.join(self.dir, "atypes.bin"), "rb").read(),
                          dtype=np.int32), np.int32).copy()
        self._chain = TorchChain(
            os.path.join(self.dir, "se_a.bin"),
            os.path.join(self.dir, "tensors.bin"),
            self.natoms, int(g["n_slots"]), int(g["n_channels"]),
            int(g["axis_neuron"]), ir, T, atypes,
            use_graph=graph, aoti_path=fit_path if graph else None,
            dtype=engine_dtype())
        return self._chain

    def atypes(self, names):
        """Element names -> the model's type indices, in the order given.

        `['O','H','H',...]` for a water file.  The model's own `type_map` decides the
        numbering, and a name the model does not know is an error rather than a silent
        zero -- a wrong type is invisible downstream, a wrong type *map* is not.
        """
        from ir.paths import atypes_from_names
        return atypes_from_names(names, self.type_map)

    def eval(self, coords, box, atypes=None, want_descriptor=False):
        """Energy, forces and virial for one or more configurations.

        `coords` is (natoms, 3) in Angstrom and `box` is 9 numbers (row-major 3x3) or a
        (3, 3) array, also in Angstrom -- the same shape of input `DeepPot.eval` takes.
        A single configuration returns scalars; a stack of them returns one entry each.

        **Atom order.**  The engine's descriptor gathers by type, so it reads atoms in
        type-grouped order, not in whatever order a structure file lists them.  Two ways
        to satisfy that:

          * pass `atypes` -- the per-atom types in the SAME order as `coords`, which is
            what `dp.atypes(names)` produces from a PDB.  Coordinates are reordered on
            the way in and forces and descriptors are put back on the way out, so both
            sides of the call are in the caller's order and the caller never has to think
            about it.  This is the form to use for a structure that came from a file.
          * omit `atypes` -- then `coords` must already be grouped by type, in ascending
            type order, and the outputs come back in that same order, unpermuted.  The
            arrays `accuracy_vs_stock.py` compares are in this form.

        **The output order is the caller's order, and it is not optional.**  An earlier
        version permuted the input and returned the engine's order unchanged, which is
        the one mistake here that cannot be seen from the result: the arrays have the
        right shape and hold the right numbers, and a per-atom comparison against a
        reference then reports a large error that looks like physics.  `max|F|`, the
        energy and the temperature are all unchanged by a permutation, so none of them
        notice.  If you ever see forces that look permuted, this is the place to look.

        Passing file-ordered coordinates without `atypes` is not detected and not
        detectable: the neighbour list is still built correctly and the numbers come out
        plausible.

        With `want_descriptor`, the descriptor matrix the engine computed is returned as
        a fourth element -- useful for checking a model against a reference, or for
        reusing an embedding downstream.  It is in the caller's order too.
        """
        import numpy as np
        if self.dir is None:
            raise RuntimeError(
                "eval() needs the products, and which ones depends on the atom count -- "
                "which only a structure or a topology can say.  Pass pdb=<structure> when "
                "constructing, or call createSystem(topology) first.")
        chain = self._torch_chain()
        c = np.asarray(coords, np.float64)

        order = None
        if atypes is not None:
            a = np.asarray(atypes, np.int32)
            if a.shape[0] != c.shape[-2]:
                raise ValueError("atypes has %d entries but there are %d atoms"
                                 % (a.shape[0], c.shape[-2]))
            order = np.argsort(a, kind="stable")
            c = np.ascontiguousarray(c[..., order, :])
            chain.set_types(np.ascontiguousarray(a[order]))

        b = np.asarray(box, np.float64).reshape(-1)
        if c.ndim == 2:
            self._check_natoms(c)
            return self._eval_one(chain, c, b, want_descriptor, order)
        bb = np.asarray(box, np.float64).reshape(len(c), -1)
        return [self._eval_one(chain, f, bx, want_descriptor, order)
                for f, bx in zip(c, bb)]

    def _check_natoms(self, coords):
        """Refuse a system of the wrong size, loudly.

        The products were built for one atom count and the engine's buffers are sized
        from it.  Handing over a different count does not raise anywhere below: the
        descriptor writes what fits, the fitting net reads it, and the caller gets
        numbers of the right shape and the wrong value.  The count is the one thing
        that can be checked cheaply, so it is checked.
        """
        got = int(coords.shape[0])
        if got != self.natoms:
            raise ValueError(
                "these products are for %d atoms but the coordinates have %d.  The "
                "product directory is named after the system it was built for, so the "
                "fix is to export for this one:  DPCE_PDB=<structure> python "
                "tools/export_products.py %s" % (self.natoms, got, self.tag))

    def _eval_one(self, chain, coords, box9, want_descriptor, order=None):
        """One configuration.  `coords` is already in engine order; `order` undoes that
        for the per-atom outputs.  See `_to_caller_order`."""
        import numpy as np
        e, _ae, F, V = chain.run_host(np.ascontiguousarray(coords, np.float64), box9)
        # The virial is a sum over all atoms -- a permutation cannot change it -- so it
        # is the one output that needs no undoing.
        out = (float(e), _to_caller_order(np.asarray(F, np.float64).reshape(-1, 3), order),
               np.asarray(V, np.float64).reshape(3, 3))
        if not want_descriptor:
            return out
        D = chain.D
        d = D.detach().cpu().numpy() if hasattr(D, "detach") else np.asarray(D)
        return out + (_to_caller_order(d[:self.natoms].copy(), order),)

    # -- reporting --------------------------------------------------------------------

    def describe(self):
        """A few lines saying what this object is holding."""
        if not self.manifest:
            return "DPCE(%s): products not built" % self.tag
        m = self.manifest
        return ("DPCE(%s)\n"
                "  model       %s\n"
                "  products    %s  (%s)\n"
                "  natoms      %s\n"
                "  elements    %s\n"
                "  precision   %s\n"
                "  engine      %s\n"
                "  fitting     %s"
                % (self.tag, self.model_path, self.dir,
                   "reused" if self.reused else "built", m.get("natoms"),
                   "-".join(m.get("type_map", [])), m.get("precision"),
                   m.get("engine_build"),
                   json.load(open(os.path.join(self.dir, "runtime.json"))).get("fitting")))

    def __repr__(self):
        return "<DPCE %s n=%s %s>" % (self.tag, self.manifest and self.manifest.get("natoms"),
                                      self.manifest and self.manifest.get("precision"))


def load(model, **kw):
    """`DPCE(...)` under a shorter name."""
    return DPCE(model, **kw)


class DeepPotentialModel(object):
    """The stock plugin's class name, backed by this engine.

    Existing scripts construct `DeepPotentialModel`, set the unit coefficients, and call
    `createSystem`.  This accepts exactly that sequence, so switching a script is one
    line -- the import -- and not a rewrite:

        # from OpenMMDeepmdPlugin import DeepPotentialModel
        from dpce import DeepPotentialModel

    `setUnitTransformCoefficients` is honoured rather than swallowed: it sets the same
    three numbers the engine uses.  A version of this that ignored them would look like
    a drop-in right up until someone passed something other than the defaults.

    What is NOT implemented is the adaptive DP region (`addParticlesToDPRegion` and
    friends).  Those raise, by name, instead of quietly doing nothing -- a region that
    silently stops being a region turns a controlled simulation into an uncontrolled one
    and says nothing.
    """

    _UNSUPPORTED = ("addParticlesToDPRegion", "getDPRegionParticles", "setDPRegionParticles",
                    "getParticleTypes", "isFixedRegion", "getCenterAtoms",
                    "getRegionRadius", "getAtomNames4DPForces", "addBond")

    def __init__(self, model_file, pdb=None, **kw):
        self._engine = DPCE(model_file, pdb=pdb, **kw)

    # -- the stock surface ------------------------------------------------------------

    def setUnitTransformCoefficients(self, coord, force, energy):
        self._engine.setUnitTransformCoefficients(coord, force, energy)

    def getCoordUnitCoefficient(self):
        return self._engine.coeffs[0]

    def getForceUnitCoefficient(self):
        return self._engine.coeffs[1]

    def getEnergyUnitCoefficient(self):
        return self._engine.coeffs[2]

    def createSystem(self, topology, particleNameLabeler="element"):
        return self._engine.createSystem(topology, particleNameLabeler=particleNameLabeler)

    def getTypes(self):
        return list(self._engine.type_map)

    # -- everything else --------------------------------------------------------------

    def __getattr__(self, name):
        if name in DeepPotentialModel._UNSUPPORTED:
            raise NotImplementedError(
                "DeepPotentialModel.%s is part of the adaptive DP region, which this "
                "engine does not implement.  It is refused rather than ignored: a region "
                "that silently stops being a region changes what the simulation is "
                "without saying so." % name)
        raise AttributeError(name)

    def __repr__(self):
        return "<DeepPotentialModel %s n=%s>" % (self._engine.tag, self._engine.natoms)


# A script that imported openmm first and this module second -- which is what every
# script using the engine does -- gets the PDB fix without calling anything.  The
# condition is on sys.modules rather than a bare import so that the export path, which
# must stay free of openmm, is not made to load it.
if "openmm.app" in sys.modules:
    _install_pdb_wrap()
