#!/usr/bin/env python
"""G3: run the generic CUDA backend against the CPU interpreter.

  python tools/g3_verify.py <tag>

Builds the plan, writes `plan.bin`, then compares the GPU forward (atom energy, total
energy) and the GPU backward (dE/ddescriptor) with `ir.interp.Interp` on the same
descriptor.  The descriptor itself is computed on the host for this check -- G3 is
the *network* backend; the parameterised descriptor is G4.
"""
import ctypes
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.planner import Planner, PlanExec               # noqa: E402
from ir.planbin import PlanWriter                      # noqa: E402
from ir.schema import load_package                     # noqa: E402
from ir.interp import Interp                           # noqa: E402
from ir.se_a import SeAContract                        # noqa: E402

from ir.paths import ROOT                  # noqa: E402, package
REF = {"v1": "v1_water_compress", "newC": "new_residual_compress",
       "newP": "new_residual_plain"}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    pkg = package(tag)
    outdir = os.path.join(ROOT, "results", "g3")
    os.makedirs(outdir, exist_ok=True)

    ir, T, _ = load_package(pkg)
    d = np.load(os.path.join(ROOT, "results", "g0",
                             "reference_%s.npz" % REF[tag]), allow_pickle=True)
    n = d["o_rmat"].shape[0]
    atype = d["_atypes_sorted"].astype(np.int64)
    nsl, ndim = int(ir["geometry"]["n_slots"]), int(ir["geometry"]["n_dim"])
    R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(n, nsl, ndim)
    sac = SeAContract(ir, T)
    D = sac.forward(R, atype)

    reuse = not (len(sys.argv) > 2 and sys.argv[2] == "noreuse")
    pl = Planner(ir, atype, reuse=reuse)
    pl.ir = ir
    pl.build()
    pl.ir = ir
    plan_path = os.path.join(outdir, "plan_%s.bin" % tag)
    w = PlanWriter(pl, T, ir["tensors"])
    nbytes = w.write(plan_path)
    s = pl.summary()
    print("=== %s plan.bin ===" % tag)
    print("  %d bytes; fwd %d nodes / %d buffers / arena %.2f MiB; "
          "vjp %d nodes / arena %.2f MiB; grouped %d covering %s"
          % (nbytes, s["n_fwd_nodes"], s["n_physical_buffers"], s["arena_MiB"],
             s["n_vjp_nodes"], s["vjp_peak_MiB"], s["n_grouped"],
             s["grouped_members"]))

    lib = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_generic.so"))
    lib.dpce_generic_create.restype = ctypes.c_void_p
    lib.dpce_generic_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.dpce_generic_error.restype = ctypes.c_char_p
    tensors_path = os.path.join(pkg, "tensors.bin")
    h = lib.dpce_generic_create(plan_path.encode(), tensors_path.encode())
    if not h:
        print("  [FAIL] create: %s" % lib.dpce_generic_error().decode())
        return 1
    nf = ctypes.c_int()
    nv = ctypes.c_int()
    fa = ctypes.c_long()
    va = ctypes.c_long()
    lib.dpce_generic_info(ctypes.c_void_p(h), ctypes.byref(nf), ctypes.byref(nv),
                          ctypes.byref(fa), ctypes.byref(va))
    print("  backend: %d fwd / %d vjp nodes, arena %.2f + %.2f MiB"
          % (nf.value, nv.value, fa.value * 8 / 1048576, va.value * 8 / 1048576))

    lib.dpce_generic_eval_host.restype = ctypes.c_int
    lib.dpce_generic_eval_host.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    Dc = np.ascontiguousarray(D, dtype=np.float64)
    atc = np.ascontiguousarray(atype, dtype=np.int32)
    e_out = np.zeros(1, dtype=np.float64)
    ae_out = np.zeros(n, dtype=np.float64)
    dd_out = np.zeros(Dc.size, dtype=np.float64)
    rc = lib.dpce_generic_eval_host(
        ctypes.c_void_p(h), Dc.ctypes.data, atc.ctypes.data, ctypes.c_long(Dc.size),
        e_out.ctypes.data, ae_out.ctypes.data, dd_out.ctypes.data)
    if rc != 0:
        print("  [FAIL] eval: %s" % lib.dpce_generic_error().decode())
        return 1

    ref = Interp(ir, T).eval(D, atype)
    checks = [
        ("atom energy (GPU vs CPU)", ae_out, ref["atom_energy"], 1e-11),
        ("total energy (GPU vs CPU)", e_out, [ref["energy"]], 1e-11),
        ("dE/ddescriptor (GPU vs CPU)", dd_out.reshape(n, -1),
         ref["dE_ddescriptor"], 1e-11),
    ]
    nfail = 0
    res = []
    for name, got, want, tol in checks:
        got = np.asarray(got, dtype=np.float64).ravel()
        want = np.asarray(want, dtype=np.float64).ravel()
        scale = max(np.abs(want).max(), 1e-30)
        rel = np.abs(got - want).max() / scale
        ok = rel < tol
        nfail += 0 if ok else 1
        res.append({"name": name, "ok": bool(ok), "rel": float(rel)})
        print("  %-32s rel=%.3e  scale=%.3e  %s"
              % (name, rel, scale, "OK" if ok else "**FAIL**"))
    lib.dpce_generic_destroy(ctypes.c_void_p(h))
    print("  => %d checks, %d failed" % (len(res), nfail))
    with open(os.path.join(outdir, "gpu_%s.json" % tag), "w") as f:
        json.dump({"summary": s, "plan_bytes": nbytes, "checks": res}, f, indent=1)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
