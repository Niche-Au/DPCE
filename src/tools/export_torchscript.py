#!/usr/bin/env python
"""IR package -> a TorchScript artifact the C++ adapter can load.

  python tools/export_torchscript.py <tag> [out.pt]

The adapter is a C++ OpenMM plugin, so the torch fitting net has to leave Python behind
before it can run in real MD.  Tracing is the shortest honest route: the module is a
fixed sequence of ops for a fixed IR, so recording that sequence once and replaying it
from libtorch gives the same arithmetic with no Python in the loop.

What gets traced is not just the forward.  `autograd.grad` executes the backward ops,
and the tracer records them too, so the artifact computes (E, per-atom E, dE/dD) from D
in one call.  That is exactly the interface the descriptor module needs, and it means
the gradient never has to be copied: the C++ side reads `data_ptr()` off the returned
tensor and hands it straight to the descriptor's backward.

The descriptor dimension is baked in, as it is in the CUDA plan -- a different atom
count is a different artifact, and both backends enforce that by shape.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (atypes_from_names, legacy_torchscript_path,   # noqa: E402
                     package, resolve_structure)
from ir.torch_backend import TorchEnergyDAG, load_ir_package   # noqa: E402
from tools.perf_round import read_pdb, engine_order            # noqa: E402


class ExportWrapper(torch.nn.Module):
    """D -> (E, per-atom E, dE/dD), as one traceable call.

    This is a thin wrapper and nothing more, because the module underneath is already a
    plain tensor program: the backward is an explicit VJP rather than `torch.autograd`,
    so there is no autograd machinery for the tracer to trip over.  Tracing a module
    that leaned on `autograd.grad` does not work -- the tracer sees no data dependence
    through the backward and refuses the trace -- which is the practical reason the VJP
    is written out by hand.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, D):
        return self.model.forward_grad(D)


def main():
    from ir.paths import use_local_scratch          # see export_aoti.py
    use_local_scratch()
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    # Same build-time choice as export_aoti.py, and the same reasoning: a traced artifact
    # has its dtype baked in, so an fp32 engine needs an fp32 trace, and the filename is
    # what carries that fact to the runtime.
    dt = torch.float32 if (os.environ.get("DPCE_AOTI_DTYPE") or os.environ.get("DPCE_FP", "double")) in ("float32", "float") \
        else torch.float64
    out = sys.argv[2] if len(sys.argv) > 2 else legacy_torchscript_path(tag, dt)

    coords, box3, names = read_pdb(resolve_structure())
    natoms = len(names)
    ir, T = load_ir_package(package(tag))
    atypes = atypes_from_names(names, ir["model"]["type_map"])
    coords, atypes = engine_order(coords, atypes)
    axis = int(ir["geometry"]["axis_neuron"])
    M = int(ir["geometry"]["n_channels"])
    ndesc = M * axis

    model = TorchEnergyDAG(ir, T, atypes, device="cuda", dtype=dt).to("cuda")
    wrap = ExportWrapper(model).eval()
    D = torch.randn(natoms, ndesc, dtype=dt, device="cuda")

    with torch.no_grad():
        traced = torch.jit.trace(wrap, (D,), check_trace=False)
    traced = torch.jit.freeze(traced)

    # the traced artifact must reproduce the eager numbers, or the export is worthless
    e_ref, ae_ref, g_ref = model.forward_grad(D)
    e_t, ae_t, g_t = traced(D)
    torch.cuda.synchronize()
    de = abs(float(e_t) - float(e_ref))
    dg = float((g_t - g_ref).abs().max())
    print("=== exported %s -> %s ===" % (tag, out))
    print("  |dE|      %.3e" % de)
    print("  |d(dE/dD)| %.3e   (scale %.6f)" % (dg, float(g_ref.abs().max())))
    if de > 1e-9 or dg > 1e-9 * float(g_ref.abs().max()):
        print("  VERDICT FAIL -- not writing the artifact")
        return 1
    # A bare relative filename has no directory to make, and os.makedirs('')
    # raises rather than doing nothing.  See ir.paths.write_atomic.
    _d = os.path.dirname(out)
    if _d:
        os.makedirs(_d, exist_ok=True)
    traced.save(out)
    print("  VERDICT PASS   wrote %.1f MB" % (os.path.getsize(out) / 1e6))

    # Same sidecar as export_aoti.py, for the same reason: a traced graph also carries
    # the shapes it was traced with, and the runtime refuses to use an artifact whose
    # recorded atom count does not match the system.  See the comment in
    # export_aoti.py and the check in adapters/openmm_ir/src/dpce_om_override.cpp.
    import json
    meta = {"natoms": int(natoms), "ndesc": int(ndesc),
            "dtype": "float32" if dt == torch.float32 else "float64", "tag": tag}
    from ir.paths import write_atomic          # see export_aoti.py
    write_atomic(out + ".meta.json", json.dumps(meta, indent=1) + "\n")
    print("  meta: %s" % meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
