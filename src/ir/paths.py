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


def package(tag):
    return os.path.join(PKG_DIR, tag + ".dpce")


def tensors(tag):
    return os.path.join(package(tag), "tensors.bin")


def plan_dir(tag):
    return os.path.join(PLAN_DIR, tag)


def aoti_path(tag, dtype=None):
    """The AOTInductor artifact for `tag`.

    An AOTI package bakes its weights in at compile time, so it is a per-dtype artifact:
    an fp32 engine cannot run an fp64 fitting net.  The default name is the historical
    one (fp64), and the fp32 build sits next to it with an explicit suffix, so both can
    live in the same tree and an engine-vs-engine comparison does not have to shuffle
    files around.

    `dtype` is a torch dtype, or None for the default.  Nothing here reads the
    environment: the caller finds out which engine it has from the shared library itself
    (`dpce_se_a_elem_size`), and this function turns that fact into a filename.
    """
    if dtype is None:
        return os.path.join(PERF_DIR, "aoti_%s.pt2" % tag)
    import torch
    if getattr(dtype, "itemsize", 8) == 4:
        return os.path.join(PERF_DIR, "aoti_%s_f32.pt2" % tag)
    return os.path.join(PERF_DIR, "aoti_%s.pt2" % tag)


def torchscript_path(tag, dtype=None):
    """The TorchScript artifact, named by dtype for the same reason aoti_path is."""
    if dtype is not None:
        import torch
        if getattr(dtype, "itemsize", 8) == 4:
            return os.path.join(PERF_DIR, "torch_%s_f32.pt" % tag)
    return os.path.join(PERF_DIR, "torch_%s.pt" % tag)


def se_a_bin(tag):
    """The descriptor parameter block.  Written by export_plan into the plan directory,
    which is also what the OpenMM adapter loads -- one file, one place."""
    return os.path.join(plan_dir(tag), "se_a.bin")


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
