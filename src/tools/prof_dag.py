#!/usr/bin/env python
"""What kernels does the fp32 energy DAG actually launch, and what do they cost?

The DAG is the largest single block in the fp32 step (0.40 ms of 0.97), and its GEMMs
run at about 29% of this card's fp32 peak -- against 87-92% for the same GEMMs at fp64.
"The DAG is slow" is not actionable; the kernel list is.

    python tools/prof_dag.py [tag] [iters]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (aoti_path, package, resolve_structure,   # noqa: E402
                      se_a_bin)
from ir.schema import load_package                              # noqa: E402
from ir.torch_chain import TorchChain, engine_dtype             # noqa: E402
from tools.perf_round import read_pdb, engine_order             # noqa: E402

V = lambda x: torch.empty(0)  # placeholder, replaced below


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "graph-compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    coords, _box3, names = read_pdb(resolve_structure())
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)

    ir, T, _ = load_package(package(tag))
    g = ir["geometry"]
    dt = engine_dtype()
    ch = TorchChain(se_a_bin(tag), os.path.join(package(tag), "tensors.bin"), natoms,
                    int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"]),
                    ir, T, atypes, aoti_path=aoti_path(tag, dt))

    print("dtype = %s   artifact = %s" % (dt, aoti_path(tag, dt)))
    D = torch.randn(natoms, int(g["n_channels"]) * int(g["axis_neuron"]),
                    dtype=dt, device="cuda")
    for _ in range(10):
        ch.aoti(D)
    torch.cuda.synchronize()

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            ch.aoti(D)
        torch.cuda.synchronize()

    ev = prof.key_averages()
    rows = [(e.self_device_time_total / iters, e.count / iters, e.key) for e in ev
            if e.self_device_time_total > 0]
    rows.sort(reverse=True)
    tot = sum(r[0] for r in rows)
    print("=== top kernels by self time (us/call) ===")
    for us, n, k in rows[:18]:
        print("  %8.2f us  x%-5.1f  %s" % (us, n, k[:96]))
    print("  ---- total %.1f us/call" % tot)

    # roll-up by family
    fam = {}
    for us, n, k in rows:
        low = k.lower()
        if "gemm" in low or "sgemm" in low or "cutlass" in low or "matmul" in low:
            f = "GEMM"
        elif "triton" in low:
            f = "Triton"
        elif "elementwise" in low or "vectorized" in low:
            f = "elementwise"
        else:
            f = "other"
        fam[f] = fam.get(f, 0.0) + us
    print("=== roll-up ===")
    for f, us in sorted(fam.items(), key=lambda x: -x[1]):
        print("  %-12s %8.2f us  %5.1f%%" % (f, us, 100.0 * us / tot if tot else 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
