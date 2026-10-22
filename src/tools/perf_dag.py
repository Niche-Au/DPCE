#!/usr/bin/env python
"""Where the energy DAG's time actually goes, node by node.

  python tools/perf_dag.py [tag] [iters]

"The energy DAG costs 2.5 ms" is not actionable.  Split into GEMM time, elementwise
memory traffic and pure launch overhead it becomes a decision: if a hundred small
nodes each cost about the same, the fix is to fuse them; if four GEMMs dominate, the
fix is the GEMM.  The backend records a CUDA event pair around every node when
DPCE_GENERIC_PROF is set, and this reports the result aggregated by op.

The per-node synchronize this needs drains the pipeline, so the totals here run a
little above the real chain -- that is fine for attribution, and the point is the
split, not the headline.
"""
import ctypes
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                 # noqa: E402
from ir.planner import Planner, OP_NAMES              # noqa: E402
from ir.schema import load_package                    # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order    # noqa: E402

PROF_MAX = 256


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    os.environ["DPCE_GENERIC_PROF"] = "1"          # read by the .so on first forward

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)   # what every real caller feeds
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    ir, T, _ = load_package(package(tag))
    pl = Planner(ir, atypes.astype(np.int64))
    pl.ir = ir
    pl.build()
    names_by_pass = {0: [OP_NAMES[nd["op"]] for nd in pl.nodes_phys],
                     1: [OP_NAMES[nd["op"]] for nd in pl.vnodes_phys]}

    ge = chain._ge
    ge.dpce_generic_prof_reset.restype = None
    ge.dpce_generic_prof_reset.argtypes = []
    ge.dpce_generic_prof_report.restype = ctypes.c_int
    ge.dpce_generic_prof_report.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]

    chain.run(coords, box9, atypes)
    for _ in range(20):
        chain.run(coords, box9, atypes)
    ge.dpce_generic_prof_reset()
    for _ in range(iters):
        chain.run(coords, box9, atypes)

    buf = np.zeros(PROF_MAX, np.float64)
    print("=== %s energy DAG, %d iterations ===" % (tag, iters))
    grand = 0.0
    for which, label in ((0, "forward"), (1, "backward")):
        n = ge.dpce_generic_prof_report(which, ctypes.c_void_p(buf.ctypes.data),
                                        PROF_MAX)
        ops = names_by_pass[which]
        k = min(len(ops), PROF_MAX)
        ms = buf[:k] / iters
        tot = ms.sum()
        grand += tot
        per_op = defaultdict(float)
        per_op_n = defaultdict(int)
        for i in range(k):
            per_op[ops[i]] += ms[i]
            per_op_n[ops[i]] += 1
        print("  --- %s: %.4f ms over %d nodes (%.2f us/node avg) ---"
              % (label, tot, k, tot / max(k, 1) * 1e3))
        for op, t in sorted(per_op.items(), key=lambda kv: -kv[1]):
            print("     %-16s %8.4f ms  x%-3d  %7.2f us each"
                  % (op, t, per_op_n[op], t / per_op_n[op] * 1e3))
        # shapes matter as much as times: 37 us for an elementwise add is either a big
        # tensor or a bug, and only the shape tells them apart
        vp = pl.vnodes_phys if which == 1 else pl.nodes_phys
        slow = sorted(range(k), key=lambda i: -ms[i])[:6]
        print("     slowest nodes:")
        for i in slow:
            rc = (vp[i].get("aux") or {}).get("rc") or (0, 0)
            mb = rc[0] * rc[1] * 8 / 1048576.0
            print("       #%-3d %-16s %7.3f ms   rows=%-6d cols=%-5d (%.2f MB)"
                  % (i, ops[i], ms[i], rc[0], rc[1], mb))
    print("  DAG total %.4f ms/call" % grand)
    return 0


if __name__ == "__main__":
    sys.exit(main())
