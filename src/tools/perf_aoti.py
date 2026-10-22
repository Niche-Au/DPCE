#!/usr/bin/env python
"""The energy DAG four ways, on an idle GPU.

  python tools/perf_aoti.py [tag] [iters]

Loads the artifacts that already exist rather than recompiling:

  cuda-plan   the plan interpreter (baseline)
  torchscript the traced module, through the same loader the adapter uses
  aoti        the AOTInductor package -- Inductor's fused kernels
  torch-graph eager torch captured into a CUDA graph

The last AOTI timing taken was under GPU contention and read 2.97/3.44 ms against an
isolated 1.51, i.e. wrong by 2x.  This script refuses to run unless the device looks
idle, because a number taken under contention is worse than no number.
"""
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, ROOT, package                     # noqa: E402
from ir.torch_backend import TorchEnergyDAG, load_ir_package    # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402

PERF = os.path.join(ROOT, "results", "perf")


def other_users():
    """How many other processes hold device memory.  Ours is the only one allowed."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True, timeout=20)
    except Exception:                                        # noqa: BLE001
        return -1
    me = os.getpid()
    return sum(1 for line in out.split() if line.strip().isdigit()
               and int(line.strip()) != me)


def timeit(fn, n=200, warm=50):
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

    others = other_users()
    if others != 0:
        print("device is busy (%s other process(es)) -- timing would be meaningless"
              % ("unknown" if others < 0 else others))
        return 2

    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    ir, T = load_ir_package(package(tag))
    ndesc = int(ir["geometry"]["n_channels"]) * int(ir["geometry"]["axis_neuron"])

    # the descriptor, from the CUDA descriptor module -- the same input for every arm
    chain, _ = build_chain(tag, atypes, natoms)
    chain.run(coords, np.diag(box3).reshape(1, 9), atypes)
    import ctypes
    hs = ctypes.c_void_p(chain._hsea)
    pos = np.ascontiguousarray(coords, np.float64)
    box = np.ascontiguousarray(np.diag(box3).reshape(1, 9), np.float64)
    chain._sa.dpce_se_a_nlist(hs, ctypes.c_void_p(pos.ctypes.data),
                              ctypes.c_void_p(box.ctypes.data),
                              ctypes.c_void_p(chain._atypes.ctypes.data))
    chain._sa.dpce_se_a_forward(hs, chain._p_nl, chain._p_rij, chain._p_ct,
                                chain._p_desc)
    D = np.zeros(int(chain._n_desc), np.float64)
    chain.from_device(chain._p_desc, D)
    Dt = torch.as_tensor(D.reshape(natoms, ndesc), dtype=torch.float64, device="cuda")

    # --- cuda plan ---------------------------------------------------------------
    ge, hg = chain._ge, ctypes.c_void_p(chain._hgen)
    e_buf, ae_buf = np.zeros(1, np.float64), np.zeros(natoms, np.float64)

    def cuda_fb():
        ge.dpce_generic_forward(hg, chain._p_desc, chain._p_ct,
                                ctypes.c_void_p(e_buf.ctypes.data),
                                ctypes.c_void_p(ae_buf.ctypes.data))
        ge.dpce_generic_backward_dev(hg, chain._p_dd, chain._n_desc)

    t_cuda = timeit(cuda_fb, iters)

    # --- torchscript -------------------------------------------------------------
    model = TorchEnergyDAG(ir, T, atypes, device="cuda").to("cuda")
    t_ts = timeit(lambda: model.forward_grad(Dt), iters)

    # --- torch + CUDA graph ------------------------------------------------------
    static = torch.empty_like(Dt)
    with torch.no_grad():
        static.copy_(Dt)
    static.requires_grad_(True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model.forward_grad(static)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        e_g, _, grad_g = model.forward_grad(static)
    torch.cuda.synchronize()
    t_graph = timeit(lambda: g.replay(), iters)

    # --- AOTInductor -------------------------------------------------------------
    t_aoti, note = float("nan"), ""
    pkg = os.path.join(PERF, "aoti_%s.pt2" % tag)
    if os.path.exists(pkg):
        try:
            mod = torch._inductor.aoti_load_package(pkg)
            t_aoti = timeit(lambda: mod(Dt), iters)
        except Exception as ex:                               # noqa: BLE001
            note = "  (aoti: %s: %s)" % (type(ex).__name__, str(ex)[:120])
    else:
        note = "  (no artifact at %s)" % pkg

    print("=== %s energy DAG, fwd+bwd, %d atoms ===" % (tag, natoms))
    print("  %-24s %8.4f ms" % ("cuda plan", t_cuda))
    print("  %-24s %8.4f ms   (%+.4f)" % ("torchscript", t_ts, t_ts - t_cuda))
    print("  %-24s %8.4f ms   (%+.4f)" % ("torch + CUDA graph", t_graph, t_graph - t_cuda))
    print("  %-24s %8.4f ms   (%+.4f)" % ("AOTInductor", t_aoti, t_aoti - t_cuda))
    if note:
        print(note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
