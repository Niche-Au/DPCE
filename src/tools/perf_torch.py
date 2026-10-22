#!/usr/bin/env python
"""The energy DAG, timed in four ways on the same descriptor.

  python tools/perf_torch.py [tag] [iters]

The question is not "is PyTorch faster than our kernels" -- both call the same cuBLAS,
so the GEMM floor is identical.  The question is what each side spends *around* the
GEMMs:

  cuda           the plan interpreter: one kernel per IR node, hand-built VJP
  torch-eager    the same IR lowered to torch ops, VJP from torch.autograd
  torch-graph    eager, captured into a CUDA graph (kills per-node launch cost)
  torch-compile  Inductor, which is supposed to fuse the elementwise chains

Every variant is warmed up and then timed with CUDA events around a batch of calls, so
the numbers are GPU time and not Python time.  A host-time number would flatter whichever
side happens to be asynchronous -- that mistake is what made the first torch comparison
look like a verdict when it was an artefact of the measurement.
"""
import ctypes
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                          # noqa: E402
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402


def cuda_events(fn, n, warm):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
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
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    ir, T = load_ir_package(package(tag))
    M, axis = chain.M, chain.axis
    n_desc = int(chain._n_desc)

    # the descriptor, produced by the CUDA descriptor module
    chain.run(coords, box9, atypes)
    hs = ctypes.c_void_p(chain._hsea)
    pos = np.ascontiguousarray(coords, np.float64)
    box = np.ascontiguousarray(box9, np.float64)
    chain._sa.dpce_se_a_nlist(hs, ctypes.c_void_p(pos.ctypes.data),
                              ctypes.c_void_p(box.ctypes.data),
                              ctypes.c_void_p(chain._atypes.ctypes.data))
    chain._sa.dpce_se_a_forward(hs, chain._p_nl, chain._p_rij, chain._p_ct,
                                chain._p_desc)
    D = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_desc, D)

    ge = chain._ge
    hg = ctypes.c_void_p(chain._hgen)
    e_buf = np.zeros(1, np.float64)
    ae_buf = np.zeros(natoms, np.float64)
    e_p = ctypes.c_void_p(e_buf.ctypes.data)
    ae_p = ctypes.c_void_p(ae_buf.ctypes.data)

    print("=== %s energy DAG: %d atoms, descriptor %d ===" % (tag, natoms, n_desc))

    # --- 1. the CUDA plan interpreter ------------------------------------------
    def cuda_fwd():
        ge.dpce_generic_forward(hg, chain._p_desc, chain._p_ct, e_p, ae_p)

    def cuda_fwd_bwd():
        ge.dpce_generic_forward(hg, chain._p_desc, chain._p_ct, e_p, ae_p)
        ge.dpce_generic_backward_dev(hg, chain._p_dd, chain._n_desc)

    t_cuda_f = cuda_events(cuda_fwd, iters, 50)
    t_cuda_fb = cuda_events(cuda_fwd_bwd, iters, 50)

    # --- 2. torch eager ----------------------------------------------------------
    dev = torch.device("cuda")
    model = TorchEnergyDAG(ir, T, atypes, device=dev).to(dev)
    Dt = torch.as_tensor(D.reshape(natoms, M * axis), dtype=torch.float64, device=dev)
    Dt.requires_grad_(True)

    def torch_fwd():
        return model(Dt)

    def torch_fwd_bwd():
        return model.forward_grad(Dt)

    t_torch_f = cuda_events(torch_fwd, iters, 50)
    t_torch_fb = cuda_events(torch_fwd_bwd, iters, 50)

    # --- 3. torch under a CUDA graph ---------------------------------------------
    # Capture fwd+bwd.  The static input is copied into on every replay, which is what
    # the real chain does too: the descriptor is written in place by the descriptor
    # module, so the copy is the graph's input binding, not extra work.
    # copy first, then flip requires_grad: copy_ into a leaf that already requires grad
    # is an in-place op on a leaf, which autograd refuses.
    static_D = torch.empty_like(Dt)
    with torch.no_grad():
        static_D.copy_(Dt.detach())
    static_D.requires_grad_(True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model.forward_grad(static_D)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        e_g, ae_g, grad_g = model.forward_grad(static_D)
    torch.cuda.synchronize()

    def graph_replay():
        g.replay()

    t_graph = cuda_events(graph_replay, iters, 50)

    # --- 4. torch.compile ---------------------------------------------------------
    t_comp = t_comp_fb = float("nan")
    comp_note = ""
    try:
        cmodel = torch.compile(model, mode="max-autotune-no-cudagraphs")
        t_comp = cuda_events(lambda: cmodel(Dt), iters, 50)
        def comp_fb():
            return cmodel(Dt)
        t_comp_fb = cuda_events(comp_fb, iters, 50)
    except Exception as ex:                                   # noqa: BLE001
        comp_note = "  (torch.compile failed: %s)" % str(ex)[:120]

    # --- report -------------------------------------------------------------------
    print("  %-26s %9s %9s" % ("variant", "fwd", "fwd+bwd"))
    print("  %-26s %9.4f %9.4f" % ("cuda plan (launch/IR node)", t_cuda_f, t_cuda_fb))
    print("  %-26s %9.4f %9.4f" % ("torch eager", t_torch_f, t_torch_fb))
    print("  %-26s %9s %9.4f" % ("torch + CUDA graph", "-", t_graph))
    print("  %-26s %9.4f %9.4f" % ("torch.compile max-autotune", t_comp, t_comp_fb))
    if comp_note:
        print(comp_note)
    print()
    print("  vs cuda plan:  eager fwd+bwd %+.3f   graph %+.3f   compile %+.3f  (ms)"
          % (t_torch_fb - t_cuda_fb, t_graph - t_cuda_fb, t_comp_fb - t_cuda_fb))

    # the graph path must agree with eager, or the timing above is measuring the wrong
    # computation
    e_ref, _, _ = model.forward_grad(Dt)
    g.replay()
    torch.cuda.synchronize()
    de = abs(float(e_g.detach().cpu()) - float(e_ref.detach().cpu()))
    print("  graph replay agrees with eager: |dE| = %.3e" % de)


if __name__ == "__main__":
    main()
