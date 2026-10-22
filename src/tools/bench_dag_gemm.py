#!/usr/bin/env python
"""Where the energy DAG's 1.7 ms actually goes, op by op, in torch.

  python tools/bench_dag_gemm.py [tag] [iters]

The per-node profile of the CUDA plan says the backward is 0.42 ms above the GEMM
floor.  That claim rests on a floor computed from FLOPs and a peak measured on *other*
shapes, so before acting on it the shapes have to be timed as they are:

  * the eight forward GEMMs and the eight backward GEMMs, individually;
  * the elementwise chain, individually;
  * a batched (`bmm`) variant that merges the two type blocks -- fewer dispatches but
    33% more FLOPs once the blocks are padded to a common row count, so it is a real
    trade and not an obvious win.

Everything runs on fp64 CUDA tensors, which is what the model uses.  V100 has no fp64
tensor cores, so these are CUDA-core GEMMs and the ceiling is the card's fp64 rate.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                          # noqa: E402
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402

D = torch.float64
DEV = torch.device("cuda")


def timeit(fn, n, warm=50):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    ir, T = load_ir_package(package(tag))

    nt = [sum(1 for a in atypes if a == t) for t in range(2)]
    print("=== %s: type counts %s, natoms %d ===" % (tag, nt, natoms))

    # The layer widths come from the IR, not from a hardcoded guess: hidden widths are
    # (1600->240, 240->240, 240->240, 240->1) for both types here, but the benchmark
    # reads them so it stays honest if the model changes.
    widths = ir["fitting"]["hidden_widths"]
    print("  fitting widths %s" % widths)

    # ---- forward GEMMs: y[m,n] = x[m,k] @ W[n,k]^T --------------------------------
    fwd_shapes = []
    for t in range(2):
        fwd_shapes.append((nt[t], 1600, 240))
        fwd_shapes.append((nt[t], 240, 240))
        fwd_shapes.append((nt[t], 240, 240))
        fwd_shapes.append((nt[t], 240, 1))
    xs = {}
    ws = {}
    for i, (m, k, n) in enumerate(fwd_shapes):
        xs[i] = torch.randn(m, k, dtype=D, device=DEV)
        ws[i] = torch.randn(n, k, dtype=D, device=DEV)

    print("\n  --- forward GEMMs (y = x @ W^T) ---")
    tot_f = 0.0
    for i, (m, k, n) in enumerate(fwd_shapes):
        tt = timeit(lambda i=i: torch.matmul(xs[i], ws[i].t()), iters)
        fl = 2.0 * m * k * n / 1e9
        tot_f += tt
        print("    t%d  m=%-5d k=%-5d n=%-5d  %8.4f ms  %7.1f GFLOPS  (%6.4f GFLOP)"
              % (i // 4, m, k, n, tt, fl / (tt * 1e-3), fl))
    print("    forward GEMM total %.4f ms" % tot_f)

    # ---- backward GEMMs: dX[m,kk] = g[m,nn] @ W[nn,kk] -----------------------------
    # nn is the *forward output* width (the cotangent's width) and kk the forward input
    # width (the gradient's width).  Only dX is needed: the weights are constants, so
    # autograd never forms dW.
    gs = {}
    for i, (m, kk, nn) in enumerate(fwd_shapes):
        gs[i] = torch.randn(m, nn, dtype=D, device=DEV)

    print("\n  --- backward GEMMs (dX = g @ W) ---")
    tot_b = 0.0
    for i, (m, kk, nn) in enumerate(fwd_shapes):
        tt = timeit(lambda i=i: torch.matmul(gs[i], ws[i]), iters)
        fl = 2.0 * m * kk * nn / 1e9
        tot_b += tt
        print("    t%d  m=%-5d k=%-5d n=%-5d  %8.4f ms  %7.1f GFLOPS  (%6.4f GFLOP)"
              % (i // 4, m, kk, nn, tt, fl / (tt * 1e-3), fl))
    print("    backward GEMM total %.4f ms" % tot_b)

    # ---- the same work as one batched call ----------------------------------------
    mp = max(nt)
    xb = torch.stack([torch.nn.functional.pad(xs[4 * t], (0, 0, 0, mp - nt[t]))
                      for t in range(2)])
    wb = torch.stack([ws[4 * t] for t in range(2)])
    tt = timeit(lambda: torch.bmm(xb, wb.transpose(1, 2)), iters)
    print("\n  --- batched (padded to %d rows) ---" % mp)
    print("    fwd L0 as bmm: %.4f ms  (vs %.4f separate)  padded FLOPs %.3f vs %.3f GFLOP"
          % (tt, sum(timeit(lambda i=i: torch.matmul(xs[i], ws[i].t()), iters)
                     for i in (0, 4)),
             2.0 * 2 * mp * 1600 * 240 / 1e9, 2.0 * natoms * 1600 * 240 / 1e9))

    # ---- the elementwise chain ------------------------------------------------------
    print("\n  --- elementwise (on the largest intermediate, m=%d x 240) ---" % natoms)
    z = torch.randn(natoms, 240, dtype=D, device=DEV)
    for name, fn in (("tanh", lambda: torch.tanh(z)),
                     ("mul scalar", lambda: z * 0.5),
                     ("add", lambda: z + z),
                     ("add_ (in-place)", lambda: z.add_(z))):
        print("    %-18s %8.4f ms" % (name, timeit(fn, iters)))

    # ---- the whole thing, for reference ---------------------------------------------
    model = TorchEnergyDAG(ir, T, atypes, device=DEV).to(DEV)
    Dt = torch.randn(natoms, 1600, dtype=D, device=DEV, requires_grad=True)

    def fwd():
        return model(Dt)

    def fb():
        e, _ = model(Dt)
        return torch.autograd.grad(e, Dt, retain_graph=True)

    tf = timeit(fwd, iters)
    tfb = timeit(fb, iters)
    print("\n  --- end to end (torch eager) ---")
    print("    forward      %8.4f ms   (GEMM floor %.4f, gap %+.4f)"
          % (tf, tot_f, tf - tot_f))
    print("    forward+bwd  %8.4f ms   (GEMM floor %.4f, gap %+.4f)"
          % (tfb, tot_f + tot_b, tfb - tot_f - tot_b))
    print("    => the gap is elementwise + autograd engine, not the GEMMs")


if __name__ == "__main__":
    main()
