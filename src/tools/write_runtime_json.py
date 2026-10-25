#!/usr/bin/env python
"""Record, next to the plan, everything the runtime needs to run this model.

    python tools/write_runtime_json.py <tag>

Writes <plan_dir>/runtime.json.  The point is to shrink what a user has to know.

Before this, running our engine from someone else's script meant exporting four
environment variables -- DPCE_GRAPH, DPCE_ADAPTER, DPCE_PLAN, DPCE_TORCH -- and getting
any of them wrong produced either a refusal or, worse, a wrong number.  But all four are
derivable from one thing the script already has: the graph path it passes to
DeepPotentialModel.  The plan directory sits next to it, and this file names the rest.

Paths are stored RELATIVE to runtime.json's own directory wherever the target is inside
the package, so the tree can be moved, copied or mounted elsewhere without editing
anything.  Anything outside the package is stored absolute, because there is no relative
path that would survive.

Fields:
  graph       the .pb this plan was built from (informational; the caller supplies it)
  natoms      the atom count the plan and the fitting-net artifact were built for
  fitting     the fitting-net artifact, relative to runtime.json, or null
  fitting_kind  "aoti" | "torchscript" | null
  elem_size   4 for an fp32 engine, 8 for fp64 -- must match the descriptor module
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import ROOT, plan_dir                      # noqa: E402
from tools.perf_round import read_pdb                    # noqa: E402
from ir.paths import resolve_structure                   # noqa: E402


def _rel(target, base):
    """Relative to `base` -- always, when a relative path exists.

    The adapter resolves a relative `fitting` against runtime.json's OWN directory, so
    the path has to be relative to that and not merely to the package root.  Returning
    absolute paths (which an earlier version did whenever the target sat outside `base`)
    works on the machine that wrote the file and nowhere else -- exactly the property
    this file exists to avoid.
    """
    if not target:
        return None
    try:
        return os.path.relpath(os.path.abspath(target),
                               os.path.abspath(base)).replace("\\", "/")
    except ValueError:                       # different drive on Windows
        return os.path.abspath(target).replace("\\", "/")


def write(tag, elem_size=None):
    pd = plan_dir(tag)
    os.makedirs(pd, exist_ok=True)

    # Which artifact, and which flavour.  AOTI wins over TorchScript when both exist,
    # which is what the runtime has always done.
    #
    # ★ The naming convention, stated once because getting it wrong is silent:
    #
    #     aoti_<tag>_f32.pt2   torch_<tag>_f32.pt     <- fp32 build
    #     aoti_<tag>.pt2       torch_<tag>.pt         <- fp64 build
    #
    # The fp32 artifact carries the suffix and the fp64 one does NOT.  An earlier version
    # of this function searched for "_f32" and "_f64" pairings, which means that on a
    # default (fp64) build none of its four candidates matched, `fitting` was written as
    # null, and the products could not run -- with one warning line and exit code 0.  The
    # name is now built from the engine's own width rather than guessed, and the other
    # width is kept as a fallback for a tree that was exported before this was fixed.
    from ir.paths import PERF_DIR
    if elem_size is None:
        try:
            from ir.products import engine_elem_size
            elem_size = engine_elem_size()
        except Exception:
            elem_size = None
    want = [] if elem_size is None else ["_f32" if elem_size == 4 else ""]
    for s in ("", "_f32"):
        if s not in want:
            want.append(s)

    fitting, kind = None, None
    for s in want:
        for base, k in (("aoti_%s%s.pt2" % (tag, s), "aoti"),
                        ("torch_%s%s.pt" % (tag, s), "torchscript")):
            p = os.path.join(PERF_DIR, base)
            if os.path.exists(p):
                fitting, kind = p, k
                break
        if fitting:
            break

    # Finding nothing is a bug, not a state to record.  The export always produces at
    # least the TorchScript artifact, so a plan directory with no fitting net beside it
    # means the search looked for the wrong names -- and writing `null` into runtime.json
    # would turn that into a run that cannot start, several steps later.
    if fitting is None:
        raise RuntimeError(
            "no fitting-net artifact found in %s for tag '%s'%s.  The export produces at "
            "least torch_%s.pt; none of the expected names exist, so the search is "
            "looking for the wrong thing rather than the artifact being absent."
            % (PERF_DIR, tag, "" if elem_size is None else " at elem_size %d" % elem_size,
               tag))

    if elem_size is None:
        elem_size = 4 if "_f32" in os.path.basename(fitting) else 8

    coords, box3, names = read_pdb(resolve_structure())
    meta = {
        "graph": _rel(os.environ.get("DPCE_GRAPH", ""), pd),
        "natoms": len(names),
        "fitting": _rel(fitting, pd) if fitting else None,
        "fitting_kind": kind,
        "elem_size": int(elem_size),
    }
    # Atomic: the adapter reads this file when it builds a Context, and it sits in a
    # directory another job may be writing at the same moment.
    from ir.paths import write_atomic
    path = os.path.join(pd, "runtime.json")
    write_atomic(path, json.dumps(meta, indent=1) + "\n")
    print("wrote %s" % path)
    for k, v in meta.items():
        print("  %-13s %s" % (k, v))
    return meta


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    write(sys.argv[1])


if __name__ == "__main__":
    main()
