#!/usr/bin/env python
"""Does libdpce_torch.so return the same gradient the CUDA plan does?

  python tools/test_torch_shim.py [tag]

The shim is the piece that carries the fitting net out of Python, so it gets checked on
its own before it is wired into an OpenMM run: a mistake here would show up as a subtly
wrong trajectory rather than as a crash.

Both sides are handed the *same* descriptor buffer -- the one the CUDA descriptor module
writes -- so any disagreement is in the fitting net and not in two different descriptors.
"""
import ctypes
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, ROOT, package                     # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402

SHIM = os.path.join(ROOT, "src", "torch_shim", "libdpce_torch.so")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box9 = np.diag(box3).reshape(1, 9)

    chain, _ = build_chain(tag, atypes, natoms)
    chain.run(coords, box9, atypes)

    # descriptor, straight from the CUDA descriptor module
    hs = ctypes.c_void_p(chain._hsea)
    pos = np.ascontiguousarray(coords, np.float64)
    box = np.ascontiguousarray(box9, np.float64)
    chain._sa.dpce_se_a_nlist(hs, ctypes.c_void_p(pos.ctypes.data),
                              ctypes.c_void_p(box.ctypes.data),
                              ctypes.c_void_p(chain._atypes.ctypes.data))
    chain._sa.dpce_se_a_forward(hs, chain._p_nl, chain._p_rij, chain._p_ct,
                                chain._p_desc)
    e_cuda, _, F_cuda, _ = chain.run(coords, box9, atypes)
    n_desc = int(chain._n_desc)
    dd_cuda = np.zeros(n_desc, np.float64)
    chain.from_device(chain._p_dd, dd_cuda)

    # --- the shim, on the very same descriptor buffer --------------------------------
    sh = ctypes.CDLL(SHIM)
    sh.dpce_torch_create.restype = ctypes.c_void_p
    sh.dpce_torch_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    sh.dpce_torch_error.restype = ctypes.c_char_p
    sh.dpce_torch_forward_dev.restype = ctypes.c_void_p
    sh.dpce_torch_forward_dev.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_void_p]
    sh.dpce_torch_grad_is_stable.restype = ctypes.c_int
    sh.dpce_torch_grad_is_stable.argtypes = [ctypes.c_void_p]

    pt = os.path.join(ROOT, "results", "perf", "torch_%s.pt" % tag)
    ht = sh.dpce_torch_create(pt.encode(), natoms, n_desc // natoms)
    if not ht:
        print("create failed: %s" % sh.dpce_torch_error().decode())
        return 1
    sh.dpce_torch_set_stream(ctypes.c_void_p(ht), ctypes.c_void_p(chain._stream.value))

    e_host = ctypes.c_double(0.0)
    p_dd = None
    for _ in range(3):
        p_dd = sh.dpce_torch_forward_dev(ctypes.c_void_p(ht), chain._p_desc,
                                         ctypes.byref(e_host))
        if not p_dd:
            print("forward failed: %s" % sh.dpce_torch_error().decode())
            return 1
    torch.cuda.synchronize()

    dd_shim = np.zeros(n_desc, np.float64)
    if p_dd is None:
        print("the shim returned a NULL gradient pointer")
        return 1
    # restype is c_void_p, so the value arrives as an int on some ctypes builds and as a
    # c_void_p on others; normalise rather than assume.
    addr = p_dd.value if isinstance(p_dd, ctypes.c_void_p) else int(p_dd)
    chain.from_device(addr, dd_shim)          # from_device wraps it itself

    print("=== torch shim vs CUDA plan, %s ===" % tag)
    print("  E  cuda %.12f   shim %.12f   |dE| %.3e"
          % (e_cuda, e_host.value, abs(e_cuda - e_host.value)))
    scale = max(np.abs(dd_cuda).max(), 1e-30)
    dmax = np.abs(dd_cuda - dd_shim).max()
    print("  dE/dD  max|cuda| %.6e   |diff| %.3e   (rel %.3e)"
          % (scale, dmax, dmax / scale))
    print("  gradient pointer stable across calls: %s"
          % ("yes" if sh.dpce_torch_grad_is_stable(ctypes.c_void_p(ht)) else
             "NO (shim falls back to copying)"))
    ok = abs(e_cuda - e_host.value) < 1e-9 and dmax < 1e-9 * scale
    print("  VERDICT %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
