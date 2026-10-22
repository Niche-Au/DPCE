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
from ir.paths import MIX_PDB                             # noqa: E402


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

    # Which artifact, and which flavour.  Searched by name rather than through
    # ir.paths.aoti_path / torchscript_path, which take a torch dtype object and are
    # keyed to how the package builds them; this tool only needs to know what exists on
    # disk, and naming the files directly keeps it from breaking if those helpers change.
    # AOTI wins over TorchScript when both exist, matching how the runtime has always
    # chosen (aoti_path's own docstring).
    from ir.paths import PERF_DIR
    fitting, kind = None, None
    for suffix, k in (("_f32.pt2", "aoti"), ("_f64.pt2", "aoti"),
                      ("_f32.pt", "torchscript"), ("_f64.pt", "torchscript")):
        base = ("aoti_%s" % tag) if suffix.endswith(".pt2") else ("torch_%s" % tag)
        p = os.path.join(PERF_DIR, base + suffix)
        if os.path.exists(p):
            fitting, kind = p, k
            break

    if elem_size is None:
        elem_size = 4 if "f32" in os.path.basename(fitting or "") else 8

    coords, box3, names = read_pdb(MIX_PDB)
    meta = {
        "graph": _rel(os.environ.get("DPCE_GRAPH", ""), pd),
        "natoms": len(names),
        "fitting": _rel(fitting, pd) if fitting else None,
        "fitting_kind": kind,
        "elem_size": int(elem_size),
    }
    path = os.path.join(pd, "runtime.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)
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
