#!/usr/bin/env python
"""The torch half of verify_any_model.py: same model, different process.

  python tools/verify_any_torch.py <workdir>

Deliberately separate.  `deepmd` needs the pip nvidia wheels on the loader path and
torch breaks under that path, so the two cannot share an interpreter -- see the note in
verify_any_model.py.  This half reads the descriptor and cotangent the CUDA chain wrote
and checks the torch lowering against them.

Run it with the package environment sourced (`. scripts/env.sh`) and *without* the
nvidia wheel path added.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.schema import load_package                        # noqa: E402
from ir.torch_backend import TorchEnergyDAG               # noqa: E402


def main():
    default = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "results", "toy3", "chain")
    wd = sys.argv[1] if len(sys.argv) > 1 else default
    pkg = os.path.join(wd, "model.dpce")
    ir, T, _ = load_package(pkg)

    atypes = np.load(os.path.join(wd, "atypes.npy")).astype(np.int64)
    natoms = int(atypes.size)
    D = np.load(os.path.join(wd, "desc.npy"))
    dd = np.load(os.path.join(wd, "dE_dD.npy"))

    model = TorchEnergyDAG(ir, T, atypes, device="cuda")
    Dt = torch.as_tensor(D.reshape(natoms, -1), dtype=torch.float64, device="cuda")
    e_t, _, g_t = model.forward_grad(Dt)
    torch.cuda.synchronize()
    g_t = g_t.cpu().numpy().reshape(-1)

    print("=== torch backend, %s" % pkg)
    print("  type_map %s  ntypes %d  natoms %d"
          % (ir["model"]["type_map"], int(ir["model"]["ntypes"]), natoms))
    print("  descriptor %d  fitting widths %s"
          % (D.size, ir["fitting"]["hidden_widths"]))
    scale = max(np.abs(dd).max(), 1e-30)
    dg = np.abs(dd - g_t).max()
    print("  E (torch)   %.12f" % float(e_t))
    print("  dE/dD  max|cuda| %.9e   max|diff| %.3e   (rel %.3e)"
          % (scale, dg, dg / scale))
    ok = dg < 1e-9 * scale
    print("  VERDICT %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
