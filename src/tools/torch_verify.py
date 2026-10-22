#!/usr/bin/env python
"""Does the torch backend compute the same energy DAG as the CUDA one?

  python tools/torch_verify.py [tag]

Both backends read the *same* IR package, so this compares two lowerings of one
description.  The descriptor is taken from the CUDA descriptor module -- that keeps the
comparison honest: any disagreement is in the energy DAG, not in two different
descriptors.

Two numbers are checked:
  E        -- the total energy
  dE/dD    -- the cotangent the descriptor's backward consumes.  This is the one that
              matters for MD: a wrong VJP still gives the right energy and the wrong
              forces.

The CUDA side's dE/dD comes from `dpce_generic_backward_dev` writing into the
descriptor's staging buffer; the torch side's comes from `torch.autograd.grad`.  The
two are produced by completely different machinery -- a hand-built plan versus
autograd -- which is exactly why the comparison is worth making.
"""
import ctypes
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, package                          # noqa: E402
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    ir, T = load_ir_package(package(tag))

    # --- CUDA side: nlist + descriptor forward, then the energy DAG -----------------
    chain.run(coords, box9, atypes)                       # warm
    hs = ctypes.c_void_p(chain._hsea)
    pos = np.ascontiguousarray(coords, np.float64)
    box = np.ascontiguousarray(box9, np.float64)
    chain._sa.dpce_se_a_nlist(hs, ctypes.c_void_p(pos.ctypes.data),
                              ctypes.c_void_p(box.ctypes.data),
                              ctypes.c_void_p(chain._atypes.ctypes.data))
    chain._sa.dpce_se_a_forward(hs, chain._p_nl, chain._p_rij, chain._p_ct,
                                chain._p_desc)
    n_desc = int(chain._n_desc)
    D = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_desc, D)

    e_cuda, ae_cuda, F_cuda, V_cuda = chain.run(coords, box9, atypes)
    # dE/dD, straight out of the descriptor's staging buffer
    dd = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_dd, dd)

    # --- torch side -----------------------------------------------------------------
    M = chain.M
    axis = chain.axis
    nsl = chain.n_slots
    dev = torch.device("cuda")
    model = TorchEnergyDAG(ir, T, atypes, device=dev).to(dev)
    Dt = torch.as_tensor(D.reshape(natoms, M * axis), dtype=torch.float64, device=dev)
    e_t, ae_t, gt = model.forward_grad(Dt)
    torch.cuda.synchronize()

    e_t = float(e_t)
    g = gt.cpu().numpy().reshape(-1)

    print("=== torch backend vs CUDA backend, %s ===" % tag)
    print("  descriptor dim   %d x %d  (%d doubles)" % (natoms, M * axis, n_desc))
    print("  E  cuda  %.12f" % e_cuda)
    print("  E  torch %.12f" % e_t)
    de = abs(e_cuda - e_t)
    print("  |dE|     %.3e   (rel %.3e)" % (de, de / max(abs(e_cuda), 1e-30)))
    scale = max(np.abs(dd).max(), 1e-30)
    dmax = np.abs(dd - g).max()
    print("  dE/dD  max|cuda| %.6e   max|torch| %.6e" % (scale, np.abs(g).max()))
    print("  |d(dE/dD)| max %.3e   (rel %.3e)" % (dmax, dmax / scale))
    print("  atom energy max|diff| %.3e"
          % np.abs(ae_cuda - ae_t.cpu().numpy()).max())
    ok = de < 1e-9 * max(1.0, abs(e_cuda)) and dmax < 1e-9 * scale
    print("  VERDICT %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
