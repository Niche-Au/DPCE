#!/usr/bin/env python
"""Write the three files the OpenMM adapter loads.

  python tools/export_plan.py <tag> [outdir]

  plan.bin     the execution plan (forward + VJP), from the planner
  se_a.bin     the descriptor parameter block
  tensors.bin  a copy of the IR package's tensor blob, which both modules read

The adapter takes the directory, not a model file: `DpceForce(<dir>)`.  Everything in
it is derived from the IR package under results/g1/, so it can be regenerated at any
time and never has to be kept in sync by hand.
"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir import seabin                                     # noqa: E402
from ir.paths import (atypes_from_names,                  # noqa: E402
                     package, plan_dir, resolve_structure)
from ir.planbin import PlanWriter                         # noqa: E402
from ir.planner import Planner                            # noqa: E402
from ir.schema import load_package                        # noqa: E402
from tools.perf_round import read_pdb                     # noqa: E402


def export(tag, outdir=None, atypes=None, fuse=True, sort_types=True):
    """Write the adapter's plan directory.

    `sort_types` is not cosmetic.  The plan bakes in the atom order it was built for --
    GatherByType stores positions into the type array -- and the OpenMM adapter hands
    the engine atoms GROUPED BY TYPE, because the model's slices assume that.  Building
    the plan in PDB order (O,H,H,O,...) and running it in engine order makes every gather
    read the wrong rows: the neighbour list is fine, the energy looks plausible for a
    step or two, and then the simulation explodes.  So the plan is built in the same
    order the adapter will use, and atypes.bin is written next to it so the adapter can
    refuse to run if they ever disagree.
    """
    # `resolve_structure`, not the lenient `pdb_path`: this is the step that decides how
    # big the plan is, and a plan built for the wrong atom count is the failure that
    # surfaces three steps later as "atypes.bin is the wrong length".
    coords, box3, names = read_pdb(resolve_structure())
    natoms = len(names)
    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    if atypes is None:
        # From the model's own type_map.  Assuming a fixed element order here is the
        # kind of thing that works for water and silently mislabels every atom of the
        # next model.
        atypes = atypes_from_names(names, ir["model"]["type_map"])
    if sort_types:
        atypes = atypes[np.argsort(atypes, kind="stable")]
    pl = Planner(ir, atypes.astype(np.int64), fuse=fuse)
    pl.ir = ir
    pl.build()
    if outdir is None:
        outdir = plan_dir(tag)
    os.makedirs(outdir, exist_ok=True)
    PlanWriter(pl, T, ir["tensors"]).write(os.path.join(outdir, "plan.bin"))
    counts = [int((atypes == t).sum()) for t in range(int(ir["geometry"]["type_count"]))]
    seabin.write(ir, os.path.join(outdir, "se_a.bin"), counts, natoms)
    shutil.copyfile(os.path.join(pkg, "tensors.bin"),
                    os.path.join(outdir, "tensors.bin"))
    # The atom order this plan was built for.  The adapter compares it against the order
    # it is about to feed and refuses to run on a mismatch -- see the note above for what
    # happens otherwise.
    np.ascontiguousarray(atypes, np.int32).tofile(os.path.join(outdir, "atypes.bin"))
    # Which engine the planner chose, and why.  The adapter reads this and dispatches:
    # a model the fast path was not compiled for must not be handed to it, and a model
    # it does fit should not pay the generic price (指导_v3 §8 G4).
    with open(os.path.join(outdir, "backend.json"), "w") as fh:
        json.dump({"backend": pl.backend, "reasons": pl.backend_reasons,
                   "tag": tag}, fh, indent=1)
    return outdir


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    out = export(tag, sys.argv[2] if len(sys.argv) > 2 else None)
    with open(os.path.join(out, "backend.json")) as fh:
        b = json.load(fh)
    print("  backend: %s%s" % (b["backend"],
                               "" if not b["reasons"] else "  (%s)" % b["reasons"][0]))
    for f in ("plan.bin", "se_a.bin", "tensors.bin"):
        p = os.path.join(out, f)
        print("  %-14s %10d B" % (f, os.path.getsize(p)))
    print("  -> %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
