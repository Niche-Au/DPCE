#!/usr/bin/env python
"""Where the time goes in the shipped chain, stage by stage.

  python tools/perf_split.py <tag> [iters]

The chain is

    nlist -> se_a forward -> [ torch energy DAG, fwd + bwd ] -> se_a backward

and all four stages run back to back on one stream, so a wall clock around the whole
thing says nothing about which one to attack next.  Each stage is bracketed with CUDA
events on that stream instead.

This is the measurement that decides where the next round of work goes -- in particular
whether the fitting net (where PyTorch and Triton live) or the descriptor (our own CUDA)
is the frontier.  Run it on an idle GPU: every number here is a difference between two
events, and under load the stages overlap with whatever else is on the card.
"""
import ctypes
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (aoti_path, package, resolve_structure,     # noqa: E402
                      se_a_bin)
from ir.torch_backend import load_ir_package                    # noqa: E402
from ir.torch_chain import TorchChain, engine_dtype             # noqa: E402
from tools.perf_round import read_pdb, engine_order             # noqa: E402

V = ctypes.c_void_p


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    # The same structure `se_a_bin` resolved the products against.  Reading a different
    # one here and there -- which is what MIX_PDB (first .pdb by sort order) amounts to
    # once products are involved -- times the descriptor against a plan built for
    # another atom count, and no number in the output says so.
    coords, _box3, names = read_pdb(resolve_structure())
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box = np.ascontiguousarray(np.diag(_box3).reshape(9), np.float64)

    ir, T = load_ir_package(package(tag))
    g = ir["geometry"]
    # the artifact follows the engine's dtype, which the library reports (see
    # ir.torch_chain.engine_dtype) -- an fp32 descriptor cannot run an fp64 fitting net
    aoti = aoti_path(tag, engine_dtype())
    ch = TorchChain(se_a_bin(tag),
                    os.path.join(package(tag), "tensors.bin"), natoms,
                    int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"]),
                    ir, T, atypes,
                    aoti_path=aoti if os.path.exists(aoti) else None)
    hs = V(ch._hsea)
    sa = ch._sa
    pos = np.ascontiguousarray(coords, np.float64)

    def one():
        p = ch.to_dev(pos)
        sa.dpce_se_a_nlist_dev(hs, V(p.value), V(box.ctypes.data), ch._p_ct)
        sa.dpce_se_a_forward(hs, ch._p_nl, ch._p_rij, ch._p_ct, V(ch.D.data_ptr()))
        e, ae, gr = ch.aoti(ch.D)
        ch.dD.copy_(gr)
        sa.dpce_se_a_backward_dev(hs, ch._p_nl, ch._p_rij, ch._p_ct,
                                  V(ch.dD.data_ptr()), ch._p_dF, V(ch._V.ctypes.data))

    # Wall clock with a synchronise after each stage.  CUDA events would avoid the
    # syncs, but `Event.elapsed_time` came back negative on this torch build, and a
    # per-stage sync costs ~10 us against a ~3 ms call -- 1%, which is far cheaper than
    # a number nobody can trust.
    stages = ["nlist", "se_a forward", "energy DAG fwd+bwd", "se_a backward"]
    acc = [0.0] * len(stages)
    n = 0

    for _ in range(20):                       # warm up: page in tables, autotune, plan
        one()
    torch.cuda.synchronize()
    for _ in range(iters):
        p = ch.to_dev(pos)
        t0 = time.perf_counter()
        sa.dpce_se_a_nlist_dev(hs, V(p.value), V(box.ctypes.data), ch._p_ct)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sa.dpce_se_a_forward(hs, ch._p_nl, ch._p_rij, ch._p_ct, V(ch.D.data_ptr()))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        e, ae, gr = ch.aoti(ch.D)
        ch.dD.copy_(gr)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        sa.dpce_se_a_backward_dev(hs, ch._p_nl, ch._p_rij, ch._p_ct,
                                  V(ch.dD.data_ptr()), ch._p_dF, V(ch._V.ctypes.data))
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        for i, (a, b) in enumerate(((t0, t1), (t1, t2), (t2, t3), (t3, t4))):
            acc[i] += (b - a) * 1e3
        n += 1

    parts = acc
    total = sum(parts)
    print("=== %s  (%d iters, natoms=%d)  energy DAG = %s  dtype = float%d"
          % (tag, n, natoms, ch.aoti and "aoti" or "eager", ch.fp_bytes * 8))
    print("    fitting net: %s" % (ch.aoti_path or "eager torch graph"))
    for name, ms in zip(stages, parts):
        print("  %-22s %8.4f ms   %5.1f %%" % (name, ms / n, ms / total * 100))
    print("  %-22s %8.4f ms   -> %.3f ns/day" % ("TOTAL", total / n, 86.4 / (total / n)))
    desc = (parts[0] + parts[1] + parts[3]) / n
    print("  %-22s %8.4f ms   %5.1f %%   (nlist + se_a fwd + se_a bwd)"
          % ("descriptor subtotal", desc, desc / (total / n) * 100))
    print("  %-22s %8.4f ms   %5.1f %%   (torch / Inductor / Triton)"
          % ("fitting net", parts[2] / n, parts[2] / total * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
