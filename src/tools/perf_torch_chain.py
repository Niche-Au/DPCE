#!/usr/bin/env python
"""The whole chain, all-CUDA versus CUDA-descriptor + torch-fitting-net.

  python tools/perf_torch_chain.py [tag] [iters]

Checks the forces agree first -- a chain that is fast and wrong is worse than the one
it replaces -- then times both end to end.  `ns/day` uses the same convention as the
OpenMM harness: one step is one femtosecond, so ns/day = 86400 / (ms_per_step * 1e-6).

The descriptor is the same code on both sides; only the fitting net changes, which is
the whole point of the comparison.
"""
import ctypes
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, ROOT, package                     # noqa: E402
from ir.torch_backend import load_ir_package                    # noqa: E402
from ir.torch_chain import TorchChain                           # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402


def nsday(ms_per_step):
    return 86400.0 / (ms_per_step * 1e-3) / 1e6


def timeit(fn, stream, n, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(stream)
    for _ in range(n):
        fn()
    b.record(stream)
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box9 = np.diag(box3).reshape(1, 9)

    # --- all-CUDA reference -----------------------------------------------------
    chain, _ = build_chain(tag, atypes, natoms)
    chain.run(coords, box9, atypes)
    e0, _, F0, V0 = chain.run(coords, box9, atypes)
    cuda_stream = torch.cuda.ExternalStream(chain._stream.value)

    # --- CUDA descriptor + torch fitting net -------------------------------------
    ir, T = load_ir_package(package(tag))
    perf = os.path.join(ROOT, "results", "perf")
    tchain = TorchChain(os.path.join(perf, "se_a_%s.bin" % tag),
                        os.path.join(package(tag), "tensors.bin"),
                        natoms, chain.n_slots, chain.M, chain.axis, ir, T, atypes)
    pos = np.ascontiguousarray(coords, np.float64)
    p = tchain.to_dev(pos)
    tchain.capture()

    e1, _, F1, V1 = tchain.run_dev(p, box9)
    torch.cuda.synchronize()

    print("=== %s: CUDA descriptor + torch fitting net ===" % tag)
    print("  E   cuda %.12f   torch %.12f   |dE| %.3e" % (e0, e1, abs(e0 - e1)))
    print("  |F| max cuda %.9f  torch %.9f   max|dF| %.3e"
          % (np.abs(F0).max(), np.abs(F1).max(), np.abs(F0 - F1).max()))
    print("  V00 cuda %.9f  torch %.9f" % (V0[0, 0], V1[0, 0]))
    ok = abs(e0 - e1) < 1e-9 and np.abs(F0 - F1).max() < 1e-9
    print("  VERDICT %s" % ("PASS" if ok else "FAIL"))

    # --- timing -------------------------------------------------------------------
    cp = chain.to_device(pos)

    def cuda_step():
        chain.run_dev(cp, box9, want_forces=False)

    def torch_step():
        tchain.run_dev(p, box9, want_forces=False)

    ms_c = timeit(cuda_step, cuda_stream, iters)
    ms_t = timeit(torch_step, torch.cuda.current_stream(), iters)
    print("\n  %-22s %9s %10s" % ("chain", "ms/step", "ns/day"))
    print("  %-22s %9.4f %10.2f" % ("cuda plan (all-CUDA)", ms_c, nsday(ms_c)))
    print("  %-22s %9.4f %10.2f" % ("torch graph (fitting net)", ms_t, nsday(ms_t)))
    print("  delta %+.4f ms/step   (%+.2f ns/day)" % (ms_t - ms_c, nsday(ms_t) - nsday(ms_c)))


if __name__ == "__main__":
    main()
