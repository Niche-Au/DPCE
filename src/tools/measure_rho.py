#!/usr/bin/env python
"""How much reuse does the coefficient table actually admit?

  python tools/measure_rho.py <tag>

`k_A` and `k_q` both read six doubles of table per (slot, channel) -- 48 bytes, once
per channel -- and nsight compute puts both at ~75% L1/TEX throughput against ~47%
compute: they are memory-bound, and the table reads are the memory.

The only way to read fewer is to reuse a coefficient row across the slots that share
its (neighbour type, table interval) group.  How much that buys is

    rho = edges / groups

per atom.  A high rho means grouping is worth building; rho near 1 means the table is
being read once per edge already and there is nothing to amortise, whatever the FLOP
count says.

`rho` is also the number the v4 guide's interval-moment analysis hinges on: it quotes
rho = 1.53 while its own complexity formula assumes a much larger reuse factor.  This
measures it.
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB                       # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "graph-compress"
    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    sa = chain._sa
    V = ctypes.c_void_p
    sa.dpce_se_a_group_keys.restype = ctypes.c_int
    sa.dpce_se_a_group_keys.argtypes = [V, V]
    sa.dpce_se_a_error.restype = ctypes.c_char_p
    sa.dpce_se_a_error.argtypes = [V]

    dpos = chain.to_device(np.ascontiguousarray(coords, np.float64))
    chain.run_dev(dpos, box9, atypes, want_forces=False, want_virial=False)  # fills R

    keys = np.zeros(natoms * chain.n_slots, np.int32)
    rc = sa.dpce_se_a_group_keys(ctypes.c_void_p(chain._hsea),
                                 ctypes.c_void_p(keys.ctypes.data))
    if rc != 0:
        print("group_keys rc=%d: %s"
              % (rc, sa.dpce_se_a_error(ctypes.c_void_p(chain._hsea)).decode()))
        return 1

    k = keys.reshape(natoms, chain.n_slots)
    real = k >= 0
    e = real.sum(axis=1).astype(np.float64)
    # distinct keys per atom, without a Python loop over 2592 rows
    srt = np.sort(np.where(real, k, -1), axis=1)
    g = (np.diff(srt, axis=1) != 0).sum(axis=1).astype(np.float64) - (e == 0)
    print("=== %s: table-reuse factor (%d atoms, %d slots)"
          % (tag, natoms, chain.n_slots))
    print("  edges/atom    mean %8.2f   min %5d  max %5d"
          % (e.mean(), e.min(), e.max()))
    print("  groups/atom   mean %8.2f   min %5d  max %5d"
          % (g.mean(), g.min(), g.max()))
    ok = g > 0
    rho = e[ok] / g[ok]
    print("  rho = E/|Q|   mean %8.3f   median %8.3f   min %.3f  max %.3f"
          % (rho.mean(), np.median(rho), rho.min(), rho.max()))
    print("  aggregate rho (sum E / sum Q)  %.3f" % (e.sum() / g.sum()))
    print()
    print("  coefficient reads per call:  direct %10.0f  |  grouped %10.0f  (x%.2f)"
          % (e.sum() * 100 * 6, g.sum() * 100 * 6, e.sum() / max(g.sum(), 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
