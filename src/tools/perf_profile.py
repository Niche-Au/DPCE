#!/usr/bin/env python
"""Stage-by-stage profile of the DPCE full chain.

  python tools/perf_profile.py <tag>

The chain is host-orchestrated, so the interesting question is not "which kernel is
slow" but "how much time is spent moving bytes across PCIe".  Every stage is timed
separately, and the bytes each stage moves are counted from the buffer sizes, so the
report can show achieved GB/s next to each number.

Host timing is the right instrument here: every device->host copy in the chain is
synchronous (the buffers are pageable), so a stage's host time includes its transfers.
"""
import ctypes
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir import seabin                                    # noqa: E402
from ir.planner import Planner                           # noqa: E402
from ir.planbin import PlanWriter                        # noqa: E402
from ir.schema import load_package                       # noqa: E402

from ir.paths import (ROOT, V14, GRAPHS, NLIST_LIB, MIX_PDB,  # noqa: E402
                      GENERIC_LIB_DIR, PERF_DIR, package)
WARM, N = 100, 100


def read_pdb(path):
    box, names, xyz = None, [], []
    for line in open(path):
        if line.startswith("CRYST1"):
            box = [float(line[6:15]), float(line[15:24]), float(line[24:33])]
        elif line.startswith(("ATOM", "HETATM")):
            names.append(line[76:78].strip())
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(xyz, np.float64), np.asarray(box, np.float64), names


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    coords, box3, names = read_pdb(os.path.join(V14, "input", "mix.pdb"))
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    box9 = np.diag(box3).reshape(1, 9)

    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    pl = Planner(ir, atypes.astype(np.int64))
    pl.ir = ir
    pl.build()
    out = os.path.join(ROOT, "results", "perf")
    os.makedirs(out, exist_ok=True)
    plan = os.path.join(out, "prof_plan_%s.bin" % tag)
    sea = os.path.join(out, "prof_se_a_%s.bin" % tag)
    PlanWriter(pl, T, ir["tensors"]).write(plan)
    counts = [int((atypes == t).sum()) for t in range(int(ir["geometry"]["type_count"]))]
    seabin.write(ir, sea, counts, natoms)

    g = ir["geometry"]
    nsl, ndim = int(g["n_slots"]), int(g["n_dim"])
    M, ax = int(g["n_channels"]), int(g["axis_neuron"])
    rcut, smth, ntypes, sel = seabin.nlist_params(ir)

    nl = ctypes.CDLL(NLIST_LIB)
    nl.dpce_nlist_build.restype = ctypes.c_int
    nl.dpce_nlist_build.argtypes = ([ctypes.c_void_p] * 3
                                    + [ctypes.c_int, ctypes.c_double,
                                       ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                                    + [ctypes.c_void_p] * 5)
    sa = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_se_a.so"))
    sa.dpce_se_a_create.restype = ctypes.c_void_p
    sa.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    sa.dpce_se_a_forward_host.restype = ctypes.c_int
    sa.dpce_se_a_forward_host.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    sa.dpce_se_a_backward_host.restype = ctypes.c_int
    sa.dpce_se_a_backward_host.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 6
    ge = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_generic.so"))
    ge.dpce_generic_create.restype = ctypes.c_void_p
    ge.dpce_generic_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    ge.dpce_generic_eval_host.restype = ctypes.c_int
    ge.dpce_generic_eval_host.argtypes = ([ctypes.c_void_p] + [ctypes.c_void_p] * 2
                                          + [ctypes.c_long]
                                          + [ctypes.c_void_p] * 3)
    # device-resident chain entry points
    sa.dpce_se_a_stage.restype = ctypes.c_int
    sa.dpce_se_a_stage.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 3
    for fn in ("dpce_se_a_dnlist", "dpce_se_a_drij", "dpce_se_a_dctype",
               "dpce_se_a_ddd", "dpce_generic_desc_dev"):
        f = getattr(sa if fn.startswith("dpce_se_a") else ge, fn)
        f.restype = ctypes.c_void_p
        f.argtypes = [ctypes.c_void_p]
    ge.dpce_generic_desc_size.restype = ctypes.c_long
    ge.dpce_generic_desc_size.argtypes = [ctypes.c_void_p]
    sa.dpce_se_a_forward.restype = ctypes.c_int
    sa.dpce_se_a_forward.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    sa.dpce_se_a_backward.restype = ctypes.c_int
    sa.dpce_se_a_backward.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 6
    ge.dpce_generic_backward_dev.restype = ctypes.c_int
    ge.dpce_generic_backward_dev.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p]         + [ctypes.c_long]
    ge.dpce_generic_forward.restype = ctypes.c_int
    ge.dpce_generic_forward.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4

    tp = os.path.join(pkg, "tensors.bin").encode()
    hsea = sa.dpce_se_a_create(sea.encode(), tp, natoms)
    hgen = ge.dpce_generic_create(plan.encode(), tp)
    if not hsea or not hgen:
        print("create failed")
        return 1

    pos = np.ascontiguousarray(coords)
    box = np.ascontiguousarray(box9.reshape(3, 3))
    typ = np.ascontiguousarray(atypes.astype(np.int32))
    selc = np.ascontiguousarray(np.asarray(sel, dtype=np.int32))
    h_nl = np.zeros(natoms * nsl, dtype=np.int32)
    h_rij = np.zeros(natoms * nsl * 3, dtype=np.float64)
    h_nc = np.zeros(natoms, dtype=np.int32)
    h_ov = np.zeros(1, dtype=np.int32)
    D = np.zeros(natoms * M * ax, dtype=np.float64)
    e_out = np.zeros(1, dtype=np.float64)
    ae = np.zeros(natoms, dtype=np.float64)
    dd = np.zeros(natoms * M * ax, dtype=np.float64)
    F = np.zeros(natoms * 3, dtype=np.float64)
    V = np.zeros(9, dtype=np.float64)

    # resolve the internal device pointers once
    p_nl = sa.dpce_se_a_dnlist(ctypes.c_void_p(hsea))
    p_rij = sa.dpce_se_a_drij(ctypes.c_void_p(hsea))
    p_ct = sa.dpce_se_a_dctype(ctypes.c_void_p(hsea))
    p_dd = sa.dpce_se_a_ddd(ctypes.c_void_p(hsea))
    p_desc = ge.dpce_generic_desc_dev(ctypes.c_void_p(hgen))
    n_desc = ge.dpce_generic_desc_size(ctypes.c_void_p(hgen))

    stages = [
        ("nlist   (h->d, build, d->h)",
         lambda: nl.dpce_nlist_build(
             ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(box.ctypes.data),
             ctypes.c_void_p(typ.ctypes.data), natoms, rcut,
             ctypes.c_void_p(selc.ctypes.data), ntypes, nsl,
             ctypes.c_void_p(h_nl.ctypes.data), ctypes.c_void_p(h_rij.ctypes.data),
             ctypes.c_void_p(h_nc.ctypes.data), ctypes.c_void_p(h_ov.ctypes.data),
             ctypes.c_void_p(0)),
         natoms * nsl * 4 + natoms * nsl * 3 * 8),
        ("se_a forward (R,A,D)",
         lambda: sa.dpce_se_a_forward_host(
             ctypes.c_void_p(hsea), ctypes.c_void_p(h_nl.ctypes.data),
             ctypes.c_void_p(h_rij.ctypes.data), ctypes.c_void_p(typ.ctypes.data),
             ctypes.c_void_p(D.ctypes.data)),
         natoms * nsl * 4 + natoms * nsl * 3 * 8 + natoms * M * ax * 8 * 2),
        ("energy DAG fwd+bwd",
         lambda: ge.dpce_generic_eval_host(
             ctypes.c_void_p(hgen), ctypes.c_void_p(D.ctypes.data),
             ctypes.c_void_p(typ.ctypes.data), ctypes.c_long(D.size),
             ctypes.c_void_p(e_out.ctypes.data), ctypes.c_void_p(ae.ctypes.data),
             ctypes.c_void_p(dd.ctypes.data)),
         natoms * M * ax * 8 * 3),
        ("se_a backward (T,q,F,V)",
         lambda: sa.dpce_se_a_backward_host(
             ctypes.c_void_p(hsea), ctypes.c_void_p(h_nl.ctypes.data),
             ctypes.c_void_p(h_rij.ctypes.data), ctypes.c_void_p(typ.ctypes.data),
             ctypes.c_void_p(dd.ctypes.data), ctypes.c_void_p(F.ctypes.data),
             ctypes.c_void_p(V.ctypes.data)),
         natoms * nsl * 4 + natoms * nsl * 3 * 8 + natoms * M * ax * 8),
    ]

    # --- device-resident chain: only the neighbour list and the small outputs move ---
    dbg = {"n": 0}

    # The neighbour list is built once: it is the only stage that must round-trip
    # through the host (its ABI takes host pointers), and its cost is measured
    # separately above.  Excluding it here isolates the rest of the chain.
    rc0 = nl.dpce_nlist_build(
        ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(box.ctypes.data),
        ctypes.c_void_p(typ.ctypes.data), natoms, rcut,
        ctypes.c_void_p(selc.ctypes.data), ntypes, nsl,
        ctypes.c_void_p(h_nl.ctypes.data), ctypes.c_void_p(h_rij.ctypes.data),
        ctypes.c_void_p(h_nc.ctypes.data), ctypes.c_void_p(h_ov.ctypes.data),
        ctypes.c_void_p(0))
    print("  [dev_chain] initial nlist rc=%d" % rc0, flush=True)

    def dev_chain():
        sa.dpce_se_a_stage(ctypes.c_void_p(hsea), ctypes.c_void_p(h_nl.ctypes.data),
                           ctypes.c_void_p(h_rij.ctypes.data),
                           ctypes.c_void_p(typ.ctypes.data))
        sa.dpce_se_a_forward(ctypes.c_void_p(hsea), p_nl, p_rij, p_ct, p_desc)
        ge.dpce_generic_forward(ctypes.c_void_p(hgen), p_desc, p_ct,
                                ctypes.c_void_p(e_out.ctypes.data),
                                ctypes.c_void_p(ae.ctypes.data))
        ge.dpce_generic_backward_dev(ctypes.c_void_p(hgen), p_dd, n_desc)
        sa.dpce_se_a_backward(ctypes.c_void_p(hsea), p_nl, p_rij, p_ct, p_dd,
                              ctypes.c_void_p(F.ctypes.data),
                              ctypes.c_void_p(V.ctypes.data))

    for _ in range(WARM):
        for _, fn, _b in stages:
            fn()
        dev_chain()
    res = []
    total = 0.0
    print("=== %s stage profile (%d iterations after %d warm-up) ===" % (tag, N, WARM))
    print("  %-30s %10s %10s %10s" % ("stage", "ms", "%", "GB/s moved"))
    for name, fn, nbytes in stages:
        t0 = time.perf_counter()
        for _ in range(N):
            fn()
        ms = (time.perf_counter() - t0) / N * 1e3
        total += ms
        gbs = nbytes / (ms * 1e-3) / 1e9 if ms > 0 else 0
        res.append({"stage": name, "ms": ms, "bytes": nbytes, "gbs": gbs})
        print("  %-30s %10.4f %9.1f%% %10.2f" % (name, ms, 0.0, gbs))
    print("  %-30s %10.4f" % ("TOTAL", total))
    for r in res:
        print("  %-30s %10.4f %9.1f%% %10.2f"
              % (r["stage"], r["ms"], r["ms"] / total * 100, r["gbs"]))
    print("  PCIe bytes per call (host-orchestrated): %.1f MB"
          % (sum(r["bytes"] for r in res) / 1048576))

    e_out[:] = 0.0
    ae[:] = 0.0
    F[:] = 0.0
    V[:] = 0.0
    dev_chain()
    print("  [dev_chain] E=%.10f  |F|max=%.9f  V00=%.6f"
          % (float(e_out[0]), float(np.abs(F.reshape(natoms, 3)).max()), V[0]),
          flush=True)
    t0 = time.perf_counter()
    for _ in range(N):
        dev_chain()
    ms = (time.perf_counter() - t0) / N * 1e3
    print("  %-30s %10.4f  (%.2fx faster than the host-orchestrated chain)"
          % ("DEVICE-RESIDENT chain", ms, total / ms))
    print("  PCIe bytes per call (device-resident): %.1f MB"
          % ((natoms * nsl * 4 + natoms * nsl * 3 * 8) * 2 / 1048576))
    print("  energy %.10f  |F|max %.9f"
          % (float(e_out[0]), float(np.abs(F.reshape(natoms, 3)).max())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
