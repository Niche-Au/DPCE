#!/usr/bin/env python
"""G3: build the execution plan for an IR package and validate it on the host.

  python tools/g3_build_plan.py <tag>

The plan is validated *before* any CUDA is involved: `PlanExec` runs it and the
result is compared against the IR's own CPU interpreter (forward E/atom energy and
the backward dE/ddescriptor).  A plan that disagrees with the interpreter is a
planner bug and must not be handed to the GPU backend.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.planner import Planner, PlanExec              # noqa: E402
from ir.schema import load_package                    # noqa: E402
from ir.interp import Interp                          # noqa: E402
from ir.se_a import SeAContract                       # noqa: E402

from ir.paths import ROOT                  # noqa: E402, package
REF = {"v1": "v1_water_compress", "newC": "new_residual_compress",
       "newP": "new_residual_plain"}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    d = np.load(os.path.join(ROOT, "results", "g0",
                             "reference_%s.npz" % REF[tag]), allow_pickle=True)
    n = d["o_rmat"].shape[0]
    atype = d["_atypes_sorted"].astype(np.int64)
    nsl, ndim = int(ir["geometry"]["n_slots"]), int(ir["geometry"]["n_dim"])
    R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(n, nsl, ndim)
    sac = SeAContract(ir, T)
    D = sac.forward(R, atype)

    pl = Planner(ir, atype)
    pl.ir = ir
    pl.build().build_vjp()
    s = pl.summary()
    print("=== %s plan ===" % tag)
    print("  nodes: fwd %d (grouped %d covering %s Linears), vjp %d"
          % (s["n_fwd_nodes"], s["n_grouped"], s["grouped_members"],
             s["n_vjp_nodes"]))
    print("  buffers: %d physical, arena %.2f MiB (naive sum %.2f MiB, saved %.2fx); "
          "vjp arena %.2f MiB"
          % (s["n_physical_buffers"], s["arena_MiB"], s["naive_MiB"],
             s["naive_MiB"] / max(s["arena_MiB"], 1e-9), s["vjp_peak_MiB"]))
    print("  fwd ops: %s" % json.dumps(s["fwd_ops"], sort_keys=True))
    print("  vjp ops: %s" % json.dumps(s["vjp_ops"], sort_keys=True))

    # ---- host execution of the plan vs the IR interpreter -------------------
    pe = PlanExec(pl, T)
    b = pe.forward(D, atype)
    ae_slot = pl.slot_map[pl.plan_of[ir["dag"]["outputs"]["atom_energy"]]]
    en_slot = pl.slot_map[pl.plan_of[ir["dag"]["outputs"]["energy"]]]
    it = Interp(ir, T)
    ref = it.eval(D, atype)
    got_ae = b[ae_slot][:n].copy()
    got_e = float(b[en_slot][0])
    d1 = np.abs(got_ae - ref["atom_energy"]).max()
    d2 = abs(got_e - ref["energy"])
    print("  plan forward: atom energy max|d|=%.3e  total |d|=%.3e"
          % (d1, d2))

    g = pe.backward(b, atype)
    dD = np.asarray(g).reshape(n, -1)
    d3 = np.abs(dD - ref["dE_ddescriptor"]).max()
    print("  plan backward: dE/ddescriptor max|d|=%.3e" % d3)

    okall = d1 < 1e-12 and d2 < 1e-12 and d3 < 1e-12
    print("  => plan validated on the host: %s" % ("PASS" if okall else "**FAIL**"))

    out = os.path.join(ROOT, "results", "g3")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "plan_%s.json" % tag), "w") as f:
        json.dump(s, f, indent=1)
    with open(os.path.join(out, "plan_%s_full.json" % tag), "w") as f:
        json.dump(pl.to_json() if hasattr(pl, "to_json") else s, f, indent=1)
    return 0 if okall else 1


if __name__ == "__main__":
    sys.exit(main())
