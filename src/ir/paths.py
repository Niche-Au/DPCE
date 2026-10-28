#!/usr/bin/env python
"""Where this package and its models live.

No absolute path is baked into the source.  The tree is located from this file's own
position, so the package can be dropped anywhere -- which is not tidiness for its own
sake: the same code runs on machines whose layouts differ, and a hardcoded path is the
first thing to break when a tree moves.

Layout this assumes:

    <pkg>/src/ir/paths.py      <- this file
    <pkg>/models/*.pb          <- the models to run; the tag is the filename stem
    <pkg>/input/               <- a starting structure (PDB)
    <pkg>/results/             <- everything derived from a model

A model is named by its tag.  `models/graph-compress.pb` has the tag
`graph-compress`, and every tool takes that tag.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")

MODELS_DIR = os.path.join(ROOT, "models")
INPUT_DIR = os.path.join(ROOT, "input")
RESULTS_DIR = os.path.join(ROOT, "results")

def _override(name, default):
    """A directory the caller may relocate without editing this file.

    Export builds into a staging directory and renames it into place, and a run against
    a standard-named products directory must read from there rather than from
    `results/`.  Both are the same three directories with a different root, so they are
    addressed by environment rather than by threading a parameter through every tool --
    the tools are also run as separate processes, where an environment variable is the
    only thing that crosses cleanly.
    """
    env = os.environ.get(name)
    return os.path.abspath(env) if env else default


PKG_DIR = _override("DPCE_IR_DIR", os.path.join(RESULTS_DIR, "ir"))      # IR per tag
PLAN_DIR = _override("DPCE_PLAN_DIR", os.path.join(RESULTS_DIR, "plan"))  # adapter reads
PERF_DIR = _override("DPCE_PERF_DIR", os.path.join(RESULTS_DIR, "perf"))  # fitting nets

GENERIC_LIB_DIR = os.path.join(SRC, "generic")
TORCH_SHIM_DIR = os.path.join(SRC, "torch_shim")
ADAPTER_LIB = os.path.join(SRC, "adapters", "openmm_ir", "libOpenMMDpceIrCUDA.so")
# The same engine with this package's own Force, linked against no part of the stock
# plugin -- so loading it does not load TensorFlow.  Preferred when it exists.
STANDALONE_LIB = os.path.join(SRC, "adapters", "openmm_ir", "libDpceForceStandalone.so")


def models():
    """tag -> path, discovered from models/.  Nothing is hardcoded: dropping a .pb in
    is the whole installation step for a new model."""
    out = {}
    if os.path.isdir(MODELS_DIR):
        for fn in sorted(os.listdir(MODELS_DIR)):
            if fn.endswith(".pb"):
                out[fn[:-3]] = os.path.join(MODELS_DIR, fn)
    return out


GRAPHS = models()


def graph(tag):
    """The .pb for `tag`, or the one `DPCE_GRAPH` names.

    The override exists for the export driver: when a model arrives uncompressed it is
    compressed to a derived file, and the IR step -- a separate process, which rebuilds
    its model table from models/ and so cannot be told in memory -- has to read that
    file rather than the original.  Everything else keeps looking the model up by tag.
    """
    env = os.environ.get("DPCE_GRAPH")
    if env:
        p = os.path.abspath(env)
        if not os.path.isfile(p):
            raise IOError("DPCE_GRAPH names a file that is not there: %s" % p)
        return p
    p = GRAPHS.get(tag)
    if p is None:
        raise KeyError("no model '%s' in %s (found: %s)"
                       % (tag, MODELS_DIR, ", ".join(sorted(GRAPHS)) or "nothing"))
    return p


def pdb_path():
    """The starting structure.

    DPCE_PDB overrides it.  Otherwise the single .pdb in input/ is used.  It is only
    read for the atom count and the element names -- the engine takes coordinates and a
    box from whatever is driving it.

    Lenient on purpose: this is a module constant (`MIX_PDB` below) evaluated at import,
    and raising here would make importing this module fail in any tree that happens to
    hold more than one structure.  Anything that is about to *decide something* from the
    structure uses `resolve_structure` instead.
    """
    env = os.environ.get("DPCE_PDB")
    if env:
        return os.path.abspath(env)
    if os.path.isdir(INPUT_DIR):
        pdbs = [f for f in sorted(os.listdir(INPUT_DIR)) if f.endswith(".pdb")]
        if pdbs:
            return os.path.join(INPUT_DIR, pdbs[0])
    return os.path.join(INPUT_DIR, "system.pdb")


def resolve_structure(explicit=None):
    """The structure to size a set of products by -- and never a guess between candidates.

    A package holding more than one .pdb has no single answer to "which system are these
    products for", and picking one by sort order is how a 1296-atom product set gets built
    for a 2592-atom run: the export succeeds, the run then fails somewhere else with a
    message about the plan, and nothing names the structure as the cause.

    So an ambiguous input/ is refused, with the candidates listed.  One implementation,
    used by both the Python entry point and the exporter -- an earlier version had the
    check on the Python side only, which is exactly the path the command-line exporter
    does not take.
    """
    if explicit:
        p = os.path.abspath(explicit)
        if not os.path.isfile(p):
            raise IOError("no such structure: %s" % p)
        return p
    env = os.environ.get("DPCE_PDB")
    if env:
        p = os.path.abspath(env)
        if not os.path.isfile(p):
            raise IOError("DPCE_PDB names a file that is not there: %s" % p)
        return p
    if os.path.isdir(INPUT_DIR):
        found = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".pdb"))
        if len(found) == 1:
            return os.path.join(INPUT_DIR, found[0])
        if len(found) > 1:
            raise ValueError(
                "%s holds %d structures, so which system is being exported cannot be "
                "inferred.  Pass --pdb <path> (or set DPCE_PDB), or keep one .pdb in "
                "input/.\n  candidates: %s"
                % (INPUT_DIR, len(found), ", ".join(found)))
    raise IOError("no .pdb in %s and none given: pass --pdb <path> or set DPCE_PDB"
                  % INPUT_DIR)


# The v1.4 hand-written engine is a separate, older version of this project.  It is
# not part of this package and nothing here needs it; the constants below exist only so
# the handful of older benchmark tools that still import them do not fail at import
# time.  They point at a sibling checkout if one happens to be there.
def _find_v14():
    env = os.environ.get("DPCE_V14")
    if env and os.path.isdir(os.path.join(env, "src")):
        return os.path.abspath(env)
    for name in ("water_dpce", "water_dpce_v14", "dpce_v14"):
        p = os.path.join(os.path.dirname(ROOT), name)
        if os.path.isdir(os.path.join(p, "src")):
            return p
    return os.path.join(os.path.dirname(ROOT), "water_dpce")


V14 = _find_v14()
V14_LIB = os.path.join(V14, "src", "runtime", "libdpce.so")
V14_CBIN = os.path.join(V14, "export", "model.cbin")
V14_FIXTURES = os.path.join(V14, "fixtures")
NLIST_LIB = os.path.join(V14, "src", "neighbor", "libdpce_nlist.so")

# The starting structure.  Kept as a module constant because the older tools import it
# by name; read it through `pdb_path()` in anything new.
MIX_PDB = pdb_path()


def write_atomic(path, text):
    """Write `text` to `path` in one step, so no reader can see a prefix of it.

    Every writer in this package that targets a path another process may also be reading
    goes through here.  It is one function on purpose: the first version of this was two,
    and the file that was missed -- the normalised structure, written next to the input
    by every `structure()` call -- tore under exactly the load the first fix was written
    for, and produced

        ValueError: Misaligned residue name: ATOM    414  H2  SO

    which is a reader halfway through a line.  `open(path, "w")` truncates the moment it
    is called; that is the whole mechanism, and it applies to every writer that does not
    rename.

    A writer that dies leaves `<name>.<pid>.tmp` behind.  No reader ever asks for that
    name, so the debris is inert rather than a hazard.
    """
    # Only when there is a directory to make.  A bare relative filename --
    # `structure("reference_III_432.pdb")`, which is how a caller in their own job
    # directory writes it -- has no directory component, and `os.makedirs('')` raises
    # FileNotFoundError rather than doing nothing.  The old `open(path, "w")` needed no
    # directory of its own, so adding this line broke a path that had always worked.
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def use_local_scratch():
    """Keep the toolkits' scratch directories inside the tree.

    Torch's Inductor and the C++ build it drives both write to `$TMPDIR`, which is `/tmp`
    on most machines.  Left alone, an export that dies partway leaves its build directory
    behind -- and a directory that is nobody's is nobody's to clean up.  One shared node
    had accumulated 450 of them, 2.6 GB, over a week of repeated test runs on the same
    model, all of it invisible from inside the package.

    Inside the tree they are visible, attributable, and go away with `results/`.  That
    also makes true what `check_regression.sh` says about this package: it can be dropped
    anywhere and leaves nothing behind outside itself.

    Not an override: a caller who set either variable has said where they want their
    scratch, and this is a default, not a policy.
    """
    scratch = os.path.join(RESULTS_DIR, ".tmp")
    if not os.environ.get("TMPDIR"):
        os.makedirs(scratch, exist_ok=True)
        os.environ["TMPDIR"] = scratch
    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        os.makedirs(os.path.join(scratch, "inductor"), exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(scratch, "inductor")


def package(tag):
    return os.path.join(PKG_DIR, tag + ".dpce")


def tensors(tag):
    return os.path.join(package(tag), "tensors.bin")


def plan_dir(tag):
    """The legacy plan directory -- also where an export WRITES when it was not told
    otherwise (`export_plan.py`, `write_runtime_json.py`).  Readers want
    `read_plan_dir`, which finds the standard-named products directory first."""
    return os.path.join(PLAN_DIR, tag)


def structure_natoms():
    """How many atoms the structure in hand has -- the number the products are named by.

    Counts ATOM/HETATM records, which is what the export counts too.  OpenMM's PDBFile
    would give a different answer on a file with duplicate atom names inside a residue:
    it drops the duplicates with a warning (`ice_II.pdb` reads as 864 that way, against
    its real 1296), and it is exactly that difference that makes the name the products
    carry disagree with the system that will run them.
    """
    path = resolve_structure()
    n = 0
    with open(path) as f:
        for line in f:
            if line[:6] in ("ATOM  ", "HETATM"):
                n += 1
    if not n:
        raise ValueError("no ATOM/HETATM records in %s" % path)
    return n


def products_dir(tag, natoms=None):
    """The standard-named products directory to read for `tag`, or None if there is none.

    Products are named by what they were built for, so one tag can have several:
    `n2592_O-H_f32` and `n1296_O-H_f32` are both `graph-compress`.  `natoms` picks one;
    without it the structure in hand does.  If that still leaves more than one -- same
    atom count, different elements -- this raises and lists them rather than choosing,
    which is the rule everywhere else in this package and for the same reason: a guess
    here produces plausible forces for the wrong system.

    None, not an error, when there is no products directory at all.  That is the legacy
    layout; it is not a mistake, and callers fall back to it.
    """
    from . import products as P          # lazy: products imports this module
    root = os.path.join(P.products_root(), P.sanitize(tag))
    if not os.path.isdir(root):
        return None
    if natoms is None:
        natoms = structure_natoms()
    prec = P.engine_precision()
    prefix, suffix = "n%d_" % int(natoms), "_" + prec
    found = [os.path.join(root, d) for d in sorted(os.listdir(root))
             if d.startswith(prefix) and d.endswith(suffix)
             and os.path.isdir(os.path.join(root, d))]
    if len(found) == 1:
        return found[0]
    if not found:
        return None
    raise ValueError(
        "%s holds %d product directories for natoms=%d precision=%s, so the atom count "
        "alone does not say which one is meant.\n  candidates: %s"
        % (root, len(found), int(natoms), prec,
           ", ".join(os.path.basename(f) for f in found)))


def _relocated():
    """True when the export driver has pointed the directories somewhere explicit.

    It matters for more than consistency with the adapter: the driver points these at
    its *staging* directory, and resolving to products/ there would read -- and then
    write -- the very directory being replaced.
    """
    return bool(os.environ.get("DPCE_PLAN_DIR") or os.environ.get("DPCE_PERF_DIR"))


def read_plan_dir(tag):
    """Where the plan is READ from: an explicit relocation, else the products directory,
    else the legacy `results/plan/<tag>`.  Same precedence as the adapter, which is the
    authority -- it is what actually loads the files."""
    if _relocated():
        return os.path.join(PLAN_DIR, tag)
    return products_dir(tag) or os.path.join(PLAN_DIR, tag)


def read_artifact_dir(tag):
    """Where the fitting net is READ from (same precedence as `read_plan_dir`)."""
    if _relocated():
        return PERF_DIR
    return products_dir(tag) or PERF_DIR


def _aoti_name(tag, dtype):
    if dtype is not None:
        import torch
        if getattr(dtype, "itemsize", 8) == 4:
            return "aoti_%s_f32.pt2" % tag
    return "aoti_%s.pt2" % tag


def _torchscript_name(tag, dtype):
    if dtype is not None:
        import torch
        if getattr(dtype, "itemsize", 8) == 4:
            return "torch_%s_f32.pt" % tag
    return "torch_%s.pt" % tag


def aoti_path(tag, dtype=None):
    """The AOTInductor artifact for `tag`, as a READER should look for it.

    An AOTI package bakes its weights in at compile time, so it is a per-dtype artifact:
    an fp32 engine cannot run an fp64 fitting net.  The default name is the historical
    one (fp64), and the fp32 build sits next to it with an explicit suffix, so both can
    live in the same tree and an engine-vs-engine comparison does not have to shuffle
    files around.

    `dtype` is a torch dtype, or None for the default.  Nothing here reads the
    environment: the caller finds out which engine it has from the shared library itself
    (`dpce_se_a_elem_size`), and this function turns that fact into a filename.

    The directory is resolved, the filename is not.  An export must use
    `legacy_aoti_path` instead -- it writes, and the resolution above is about reading.
    """
    return os.path.join(read_artifact_dir(tag), _aoti_name(tag, dtype))


def torchscript_path(tag, dtype=None):
    """The TorchScript artifact, named by dtype for the same reason `aoti_path` is, and
    read from the same resolved directory."""
    return os.path.join(read_artifact_dir(tag), _torchscript_name(tag, dtype))


def legacy_aoti_path(tag, dtype=None):
    """Where an EXPORT writes the AOTInductor artifact: the directory it was pointed at
    (`DPCE_PERF_DIR`, set by the export driver) or the legacy `results/perf`."""
    return os.path.join(PERF_DIR, _aoti_name(tag, dtype))


def legacy_torchscript_path(tag, dtype=None):
    return os.path.join(PERF_DIR, _torchscript_name(tag, dtype))


def se_a_bin(tag):
    """The descriptor parameter block.  Written by export_plan into the plan directory,
    which is also what the OpenMM adapter loads -- one file, one place."""
    return os.path.join(read_plan_dir(tag), "se_a.bin")


def atypes_from_names(names, type_map):
    """Element names -> type indices, in the model's own order.

    The model's `type_map` decides, not the alphabet and not the order the elements
    happen to appear in the structure.  Getting this wrong is silent: the neighbour
    list is built against the wrong per-atom types and the energy comes out plausible
    and wrong.
    """
    import numpy as np
    pos = {str(e): i for i, e in enumerate(type_map)}
    missing = sorted(set(names) - set(pos))
    if missing:
        raise ValueError("the structure has elements the model does not: %s "
                         "(model type_map: %s)" % (missing, list(type_map)))
    return np.asarray([pos[n] for n in names], np.int32)
