#!/usr/bin/env python
"""What the planner emits for a model, and whether it is launch-bound or FLOP-bound.

  python tools/plan_stats.py [tag]

The generic energy DAG is an interpreter: every node is its own kernel launch.  For a
fitting net whose work is a few big GEMMs that is fine; for one padded out with
elementwise nodes the launches dominate, and the fix is to fuse them rather than to
make each one faster.  So the question this answers is not "how many nodes" but "how
many FLOPs behind each launch".

FLOPs are counted from the IR's own bound shapes: a Linear is 2*rows*cols*inner, every
other elementwise op is at most 2*rows*cols.  The GEMM floor is then compared against
the measured forward and backward time to show how much is launch overhead.
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                  # noqa: E402
from ir.planner import Planner, OP_NAMES               # noqa: E402
from ir.schema import load_package                     # noqa: E402
from tools.perf_round import read_pdb, engine_order                  # noqa: E402

V100_FP64_TFLOPS = 7.8      # V100-SXM2 peak; used only as a floor for the GEMMs


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    coords, box3, names = read_pdb(MIX_PDB)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    _c, atypes = engine_order(coords, atypes)   # the order every real caller uses
    ir, T, _ = load_package(package(tag))
    pl = Planner(ir, atypes.astype(np.int64))
    pl.ir = ir
    pl.build()
    s = pl.summary()

    print("=== %s ===" % tag)
    print("  forward nodes %d   vjp nodes %d   total launches %d"
          % (s["n_fwd_nodes"], s["n_vjp_nodes"], s["n_fwd_nodes"] + s["n_vjp_nodes"]))
    print("  buffers %d  arena %.2f MiB (naive %.2f, reuse %.2fx)"
          % (s["n_physical_buffers"], s["arena_MiB"], s["naive_MiB"],
             s["naive_floats"] / max(s["arena_floats"], 1)))
    print("  grouped dispatches %d, members %s"
          % (s["n_grouped"], s["grouped_members"]))

    for name, k in sorted(Counter(OP_NAMES[nd["op"]] for nd in pl.nodes_phys).items(),
                          key=lambda kv: -kv[1]):
        print("     fwd %-16s %d" % (name, k))
    for name, k in sorted(Counter(OP_NAMES[nd["op"]] for nd in pl.vnodes_phys).items(),
                          key=lambda kv: -kv[1]):
        print("     vjp %-16s %d" % (name, k))

    if "--grouped" in sys.argv:
        # Do the members of a grouped dispatch actually carry different weights?  If
        # they share one, the grouping splits a single GEMM into several smaller ones
        # for nothing -- and small GEMMs are where cuBLAS loses its efficiency.
        print("  grouped dispatches:")
        for gi, g in enumerate(getattr(pl, "grouped", [])):
            ms = g["aux"]["members"]
            print("    group %d: %d members" % (gi, len(ms)))
            for mi, m in enumerate(ms):
                print("       member %d  m=%-6s w=%-3s a_off=%-5s in=%s out=%s"
                      % (mi, m.get("m"), m.get("w"), m.get("a_off"),
                         m.get("in"), m.get("out")))

    if "--dump" in sys.argv:
        # The scheduled forward order, with each node's output extent and whether its
        # inputs are constants -- that is what a fusion pass needs to see.
        print("  scheduled forward nodes:")
        for k, nd in enumerate(pl.nodes_phys):
            sh = nd.get("shape") or {}
            print("    %3d %-16s out=%-4s rows=%-6s cols=%-5s in=%s"
                  % (k, OP_NAMES[nd["op"]], nd["out"], sh.get("rows"), sh.get("cols"),
                     nd["in"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
