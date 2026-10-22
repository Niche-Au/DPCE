#!/usr/bin/env python
"""G4: full-chain GPU verification of the parameterised se_e2_a descriptor.

  python tools/g4_verify.py <tag>

Chain exercised entirely on the GPU:

    nlist, rij (from the graph reference)
        -> dpce_se_a_forward      R -> A -> D
        -> dpce_generic           energy DAG forward   -> E, atom energy
        -> dpce_generic           energy DAG backward  -> dE/dD
        -> dpce_se_a_backward     T -> q -> F, V

and compared with the frozen graph's own `o_descriptor`, `o_energy`,
`o_atom_energy`, `o_force` and `o_virial`.

The neighbour list itself is *not* rebuilt here: it is model-independent and already
parameterised and verified in the v1.4 library (S2, 16/16 tests).  G4 is the
descriptor, so the verification feeds the graph's own `o_nlist` / `o_rij`.
"""
import ctypes
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir import seabin                                    # noqa: E402
from ir.planner import Planner, PlanExec                 # noqa: E402
from ir.planbin import PlanWriter                        # noqa: E402
from ir.schema import load_package                       # noqa: E402
from ir.interp import Interp                             # noqa: E402
from ir.se_a import SeAContract                          # noqa: E402

from ir.paths import ROOT                  # noqa: E402, package
REF = {"compress": "v1_water_compress",
       "compress-residual": "new_residual_compress",
       "uncompressed": "new_residual_plain"}


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress-residual"
    pkg = package(tag)
    outdir = os.path.join(ROOT, "results", "g4")
    os.makedirs(outdir, exist_ok=True)
    ir, T, _ = load_package(pkg)
    d = np.load(os.path.join(ROOT, "results", "g0",
                             "reference_%s.npz" % REF[tag]), allow_pickle=True)
    n = int(d["o_rmat"].shape[0])
    nsl = int(ir["geometry"]["n_slots"])
    ndim = int(ir["geometry"]["n_dim"])
    atype = d["_atypes_sorted"].astype(np.int32)
    nlist = np.ascontiguousarray(d["o_nlist"].reshape(n, nsl).astype(np.int32))
    rij = np.ascontiguousarray(
        np.asarray(d["o_rij"], dtype=np.float64).reshape(n, nsl, 3))
    box3 = np.asarray(d["_box3"], dtype=np.float64)
    coords = np.asarray(d["_coords_sorted"], dtype=np.float64)

    # ---- plan + se_a parameters ------------------------------------------
    pl = Planner(ir, atype.astype(np.int64))
    pl.ir = ir
    pl.build()
    plan_path = os.path.join(outdir, "plan_%s.bin" % tag)
    PlanWriter(pl, T, ir["tensors"]).write(plan_path)
    sea_path = os.path.join(outdir, "se_a_%s.bin" % tag)
    counts = [int((atype == t).sum()) for t in range(int(ir["geometry"]["type_count"]))]
    nbytes = seabin.write(ir, sea_path, counts, n)
    kind = ir["embedding"]["kind"]
    print("=== %s full chain (%s embedding) ===" % (tag, kind))
    print("  se_a.bin %d bytes; ntypes=%d n_slots=%d M=%d axis=%d n_dim=%d %s=%d"
          % (nbytes, ir["geometry"]["type_count"], nsl,
             ir["geometry"]["n_channels"], ir["geometry"]["axis_neuron"], ndim,
             "tables" if kind == "tabulated" else "mlp groups",
             len(ir["embedding"].get("tables") or ir["embedding"]["groups"])))

    # ---- host reference for the descriptor --------------------------------
    print("  [dbg] host reference ...", flush=True)
    sac = SeAContract(ir, T)
    R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(n, nsl, ndim)
    Dref = sac.forward(R, atype.astype(np.int64))
    print("  [dbg] host reference ok", flush=True)

    # ---- GPU: se_a forward -> D -------------------------------------------
    lib = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_se_a.so"))
    lib.dpce_se_a_create.restype = ctypes.c_void_p
    lib.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.dpce_se_a_error.restype = ctypes.c_char_p
    tensors_path = os.path.join(pkg, "tensors.bin")
    print("  [dbg] se_a create ...", flush=True)
    h = lib.dpce_se_a_create(sea_path.encode(), tensors_path.encode(), n)
    print("  [dbg] se_a create -> %s" % bool(h), flush=True)
    if not h:
        print("  [FAIL] se_a create: %s" % lib.dpce_se_a_error().decode())
        return 1
    lib.dpce_se_a_forward.restype = ctypes.c_int
    lib.dpce_se_a_forward.argtypes = [ctypes.c_void_p] * 1 + [ctypes.c_void_p] * 3 \
        + [ctypes.c_void_p]
    lib.dpce_se_a_backward.restype = ctypes.c_int
    lib.dpce_se_a_backward.argtypes = [ctypes.c_void_p] * 1 + [ctypes.c_void_p] * 4 \
        + [ctypes.c_void_p] * 2

    Dc = np.zeros((n, Dref.shape[1]), dtype=np.float64)
    nl = np.ascontiguousarray(nlist)
    rj = np.ascontiguousarray(rij)
    at = np.ascontiguousarray(atype)
    print("  [dbg] py ptrs h=%#x nl=%#x rj=%#x at=%#x D=%#x"
          % (h, nl.ctypes.data, rj.ctypes.data, at.ctypes.data, Dc.ctypes.data),
          flush=True)
    rc = lib.dpce_se_a_forward_host(
        ctypes.c_void_p(h), ctypes.c_void_p(nl.ctypes.data),
        ctypes.c_void_p(rj.ctypes.data), ctypes.c_void_p(at.ctypes.data),
        ctypes.c_void_p(Dc.ctypes.data))
    if rc != 0:
        print("  [FAIL] se_a forward: %s" % lib.dpce_se_a_error().decode())
        return 1
    rel_D = np.abs(Dc - Dref).max() / max(np.abs(Dref).max(), 1e-30)
    print("  [dbg] R_ref head=%s  A_host(ct0) head=%s"
          % (np.array2string(R.reshape(-1)[:4], precision=6),
             np.array2string(sac._abar(R[:2], 0)[0].reshape(-1)[:4], precision=6)),
          flush=True)
    print("  [dbg] D: max|d|=%.3e rel=%.3e  |D_gpu|max=%.3e |D_ref|max=%.3e"
          % (np.abs(Dc - Dref).max(), rel_D, np.abs(Dc).max(), np.abs(Dref).max()),
          flush=True)
    bad = np.argwhere(np.abs(Dc - Dref) > 1e-6 * max(np.abs(Dref).max(), 1e-30))
    print("  [dbg] mismatching entries: %d of %d; first rows %s"
          % (len(bad), Dc.size, sorted(set(bad[:, 0].tolist()))[:8]), flush=True)
    if len(bad):
        r0 = bad[0]
        print("  [dbg] first mismatch at %s: gpu=%.10g ref=%.10g"
              % (tuple(r0), Dc[r0[0], r0[1]], Dref[r0[0], r0[1]]), flush=True)

    # ---- layer-by-layer check: R, A ---------------------------------------
    lib.dpce_se_a_dump.restype = ctypes.c_int
    lib.dpce_se_a_dump.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    Rg = np.zeros(n * nsl * ndim, dtype=np.float64)
    lib.dpce_se_a_dump(ctypes.c_void_p(h), 0, ctypes.c_void_p(Rg.ctypes.data))
    Rref = R.reshape(-1)
    if ir["embedding"]["kind"] == "mlp":
        from ir.interp import SubDAG
        M = int(ir["geometry"]["n_channels"])
        Gg = np.zeros(n * nsl * M, dtype=np.float64)
        lib.dpce_se_a_dump(ctypes.c_void_p(h), 4, ctypes.c_void_p(Gg.ctypes.data))
        Gg = Gg.reshape(n, nsl, M)
        off_ct = 0
        Gh = np.zeros((n, nsl, M))
        for ct in range(int(ir["geometry"]["type_count"])):
            nct = int((atype == ct).sum())
            off_nb = 0
            for nb in range(int(ir["geometry"]["type_count"])):
                sl = int(ir["geometry"]["sel"][nb])
                gr = [g for g in ir["embedding"]["groups"]
                      if g["center_type"] == ct and g["neighbor_type"] == nb]
                if gr and sl > 0:
                    sd = SubDAG(gr[0]["subdag"], T)
                    x = R[off_ct:off_ct + nct, off_nb:off_nb + sl, 0].reshape(-1, 1)
                    v = sd.forward({"x": x})
                    y = v[sd.outputs["y"]]
                    Gh[off_ct:off_ct + nct, off_nb:off_nb + sl, :] =                         y.reshape(nct, sl, M)
                off_nb += sl
            off_ct += nct
        relG = np.abs(Gg - Gh).max() / max(np.abs(Gh).max(), 1e-30)
        print("  [dbg] G : rel=%.3e  |G_gpu|max=%.4g |G_host|max=%.4g"
              % (relG, np.abs(Gg).max(), np.abs(Gh).max()), flush=True)
        print("  [dbg] G head gpu =%s" % np.array2string(Gg[0, 0, :4], precision=6),
              flush=True)
        print("  [dbg] G head host=%s" % np.array2string(Gh[0, 0, :4], precision=6),
              flush=True)
        bad = np.argwhere(np.abs(Gg - Gh) > 1e-6 * max(np.abs(Gh).max(), 1e-30))
        print("  [dbg] G mismatch %d of %d, first at %s"
              % (len(bad), Gg.size, tuple(bad[0]) if len(bad) else None), flush=True)

    print("  [dbg] R : max|d|=%.3e  |R_gpu|max=%.4g  |R_ref|max=%.4g"
          % (np.abs(Rg - Rref).max(), np.abs(Rg).max(), np.abs(Rref).max()),
          flush=True)
    Ag = np.zeros(n * ndim * int(ir["geometry"]["n_channels"]), dtype=np.float64)
    lib.dpce_se_a_dump(ctypes.c_void_p(h), 1, ctypes.c_void_p(Ag.ctypes.data))
    Ah = sac._abar(R, 0)
    print("  [dbg] A : |A_gpu|max=%.4g  (host A(ct=0) |max|=%.4g)"
          % (np.abs(Ag).max(), np.abs(Ah).max()), flush=True)

    # ---- GPU: energy DAG forward + backward -------------------------------
    g = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_generic.so"))
    g.dpce_generic_create.restype = ctypes.c_void_p
    g.dpce_generic_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    g.dpce_generic_error.restype = ctypes.c_char_p
    g.dpce_generic_eval_host.restype = ctypes.c_int
    g.dpce_generic_eval_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_long,
                                         ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p]
    print("  [dbg] generic create ...", flush=True)
    gh = g.dpce_generic_create(plan_path.encode(), tensors_path.encode())
    print("  [dbg] generic create -> %s" % bool(gh), flush=True)
    if not gh:
        print("  [FAIL] generic create: %s" % g.dpce_generic_error().decode())
        return 1
    e_out = np.zeros(1, dtype=np.float64)
    ae_out = np.zeros(n, dtype=np.float64)
    dd_out = np.zeros(Dc.size, dtype=np.float64)
    # every pointer argument goes through c_void_p explicitly: passing a raw Python
    # int to a c_void_p parameter truncates the upper 32 bits on this platform
    rc = g.dpce_generic_eval_host(
        ctypes.c_void_p(gh), ctypes.c_void_p(Dc.ctypes.data),
        ctypes.c_void_p(at.ctypes.data), ctypes.c_long(Dc.size),
        ctypes.c_void_p(e_out.ctypes.data), ctypes.c_void_p(ae_out.ctypes.data),
        ctypes.c_void_p(dd_out.ctypes.data))
    if rc != 0:
        print("  [FAIL] generic eval: %s" % g.dpce_generic_error().decode())
        return 1

    # ---- GPU: se_a backward -> F, V ---------------------------------------
    F = np.zeros(n * 3, dtype=np.float64)
    V = np.zeros(9, dtype=np.float64)
    rc = lib.dpce_se_a_backward_host(
        ctypes.c_void_p(h), ctypes.c_void_p(nl.ctypes.data),
        ctypes.c_void_p(rj.ctypes.data), ctypes.c_void_p(at.ctypes.data),
        ctypes.c_void_p(dd_out.ctypes.data), ctypes.c_void_p(F.ctypes.data),
        ctypes.c_void_p(V.ctypes.data))
    if rc != 0:
        print("  [FAIL] se_a backward: %s" % lib.dpce_se_a_error().decode())
        return 1

    # ---- compare ----------------------------------------------------------
    Eref = float(np.asarray(d["o_energy"]).ravel()[0])
    aeref = np.asarray(d["o_atom_energy"], dtype=np.float64).reshape(-1)
    Fref = np.asarray(d["o_force"], dtype=np.float64).reshape(n, 3)
    Vref = np.asarray(d["o_virial"], dtype=np.float64).reshape(3, 3)
    checks = [
        ("descriptor D (GPU vs host)", Dc, Dref, 1e-11),
        ("atom energy (GPU vs graph)", ae_out, aeref, 1e-11),
        ("total energy (GPU vs graph)", e_out, [Eref], 1e-11),
        ("force (GPU vs graph)", F.reshape(n, 3), Fref, 1e-9),
        ("virial (GPU vs graph)", V.reshape(3, 3), Vref, 1e-9),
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
        res.append({"name": name, "ok": bool(ok), "rel": float(rel),
                    "scale": float(scale)})
        print("  %-30s rel=%.3e  scale=%.3e  %s"
              % (name, rel, scale, "OK" if ok else "**FAIL**"))
    lib.dpce_se_a_destroy(ctypes.c_void_p(h))
    g.dpce_generic_destroy(ctypes.c_void_p(gh))
    print("  => %d checks, %d failed" % (len(res), nfail))
    with open(os.path.join(outdir, "gpu_%s.json" % tag), "w") as f:
        json.dump({"tag": tag, "se_a_bytes": nbytes, "checks": res}, f, indent=1)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
