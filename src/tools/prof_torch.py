#!/usr/bin/env python
"""What kernels does the torch backward actually launch, and what do they cost?

  python tools/prof_torch.py [tag] [iters]

`bench_dag_gemm.py` establishes that the GEMMs are at peak and the remaining 0.41 ms of
the backward is elsewhere.  "Elsewhere" is not actionable -- the next question is how
many kernels autograd emits for the elementwise chain and how long each one runs.  If it
is twenty kernels at 15 us each, the fix is fusion; if it is two at 200 us, the fix is
something else entirely.

Reports the top CUDA kernels by self time, plus a per-op-type roll-up, so the decision
is made on the actual list rather than on the op count in the IR.
"""
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                          # noqa: E402
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import read_pdb, engine_order            # noqa: E402


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    ir, T = load_ir_package(package(tag))
    model = TorchEnergyDAG(ir, T, atypes, device="cuda").to("cuda")
    D = torch.randn(natoms, 1600, dtype=torch.float64, device="cuda",
                    requires_grad=True)

    def step():
        e, _ = model(D)
        torch.autograd.grad(e, D, retain_graph=True)

    for _ in range(20):
        step()
    torch.cuda.synchronize()

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            step()
        torch.cuda.synchronize()

    print("=== %s torch backward, %d iterations ===" % (tag, iters))
    rows = []
    for ev in prof.key_averages():
        if ev.self_device_time_total <= 0:
            continue
        rows.append((ev.self_device_time_total / iters, ev.count // iters,
                     ev.key[:78]))
    rows.sort(reverse=True)
    print("  %9s %6s  %s" % ("us/call", "count", "kernel"))
    tot = 0.0
    for us, cnt, key in rows[:28]:
        tot += us
        print("  %9.2f %6d  %s" % (us, cnt, key))
    print("  --- top-28 subtotal %.1f us/call ---" % tot)

    # roll-up by family, so the shape of the problem is visible without reading 28 names
    fam = defaultdict(float)
    famn = defaultdict(int)
    for ev in prof.key_averages():
        if ev.self_device_time_total <= 0:
            continue
        k = ev.key
        if "gemm" in k.lower() or "cutlass" in k.lower() or "magma" in k.lower():
            f = "GEMM"
        elif "elementwise" in k.lower() or "vectorized" in k.lower():
            f = "elementwise"
        elif "reduce" in k.lower():
            f = "reduce"
        elif "copy" in k.lower() or "cat" in k.lower() or "narrow" in k.lower():
            f = "copy/cat"
        elif "tanh" in k.lower() or "sigmoid" in k.lower():
            f = "activation"
        else:
            f = "other"
        fam[f] += ev.self_device_time_total / iters
        famn[f] += ev.count // iters
    print("\n  --- by family ---")
    for f, us in sorted(fam.items(), key=lambda kv: -kv[1]):
        print("  %-14s %9.1f us/call   (%d kernels/call)" % (f, us, famn[f]))
    print("  %-14s %9.1f us/call" % ("TOTAL", sum(fam.values())))


if __name__ == "__main__":
    main()
