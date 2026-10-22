#!/usr/bin/env python
"""Per-kernel split of the descriptor backward (and forward), on the device path.

  python tools/perf_se_a.py [tag] [iters]

The descriptor backward is the second-largest block in the chain after the energy DAG,
and "it costs 1 ms" says nothing about what to do: the table lookups, the force scatter
and the virial reduction are three different problems with three different fixes.  The
module records a CUDA event pair around each kernel when DPCE_SE_A_PROF is set.

The per-kernel synchronize this needs drains the pipeline, so the total here runs a
little above the real chain; the point is the split, not the headline.
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB                       # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402

N = 20


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    os.environ["DPCE_SE_A_PROF"] = "1"

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)   # what every real caller feeds
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    sa = chain._sa
    sa.dpce_se_a_prof_reset.restype = None
    sa.dpce_se_a_prof_reset.argtypes = []
    sa.dpce_se_a_prof_report.restype = ctypes.c_int
    sa.dpce_se_a_prof_report.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

    # The production configuration: the OpenMM adapter asks for forces only, and the
    # module skips the virial reduction when it is not wanted.  Profiling with a virial
    # requested would report a strictly heavier chain than the one that ships, and the
    # virial kernels are two of the larger entries in the table.
    dpos = chain.to_device(np.ascontiguousarray(coords, np.float64))
    chain.run_dev(dpos, box9, atypes, want_virial=False)
    for _ in range(20):
        chain.run_dev(dpos, box9, atypes, want_forces=False, want_virial=False)
    sa.dpce_se_a_prof_reset()
    for _ in range(iters):
        chain.run_dev(dpos, box9, atypes, want_forces=False, want_virial=False)

    buf = np.zeros(N, np.float64)
    n = sa.dpce_se_a_prof_report(ctypes.c_void_p(buf.ctypes.data), N, None)
    # The slot order is fixed by the module; the grouping is what makes the table
    # readable -- the neighbour list, the descriptor forward and the descriptor
    # backward are three separate budgets.
    # The order is the module's slot order, not a logical grouping: the report is
    # positional, so a list that reads better but does not match the slots silently
    # relabels every row.  Slots 0-7 backward, 8-10 forward, 11-12 neighbour list.
    groups = [("descriptor backward", ["k_T", "k_q", "memset F", "k_fv_center",
                                       "k_fv_scatter", "k_virial", "k_virial_finish",
                                       "V D2H"]),
              ("descriptor forward", ["k_R", "k_A", "k_D"]),
              ("neighbour list", ["kn_wrap", "nlist build"]),
              # breakdown of `nlist build`; overlaps the row above, so no subtotal
              ("  nlist breakdown", ["kn_count", "kn_scan", "kn_scatter", "kn_nlist"])]
    names = [nm for _g, ns in groups for nm in ns]
    ms = buf / max(iters, 1)
    print("=== %s descriptor chain, %d iterations (%d profiled calls) ==="
          % (tag, iters, n))
    # The "  "-prefixed groups are a breakdown of a row above them, not more work:
    # counting them in the total double-counts the neighbour list.
    counted = sum(len(ns) for gname, ns in groups if not gname.startswith("  "))
    tot = ms[:counted].sum()
    print("  %-18s %10s %8s" % ("kernel", "ms", "% of total"))
    i = 0
    for gname, ns in groups:
        gtot = 0.0
        print("  -- %s" % gname)
        for nm in ns:
            v = ms[i]; gtot += v; i += 1
            print("     %-15s %10.4f %7.1f%%" % (nm, v, v / tot * 100 if tot else 0))
        if not gname.startswith("  "):
            print("     %-15s %10.4f %7.1f%%" % ("subtotal", gtot,
                                                  gtot / tot * 100 if tot else 0))
    print("  %-18s %10.4f" % ("TOTAL", tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
