#!/usr/bin/env python
"""Check the device-resident neighbour list against the v1.4 reference builder.

  python tools/g4_verify_nlist.py [tag]

The two must agree bit for bit.  They are the same algorithm -- cell list, bitonic
sort on (type, distance, image index), then the nearest sel[b] per neighbour type --
but they are now two separate copies of it, so the copy needs a test rather than an
assumption.  A neighbour list that is subtly wrong does not fail loudly; it produces
a plausible energy with the wrong neighbours, which is exactly the failure mode this
whole chain exists to avoid.

Compares the index list, the displacement vectors, and the overflow flag, over the
real water box and over a jittered conformation (so the periodic wrapping and the
re-selection path are exercised too).
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir import seabin                                    # noqa: E402
from ir.chain import DeviceChain                         # noqa: E402
from ir.planner import Planner                           # noqa: E402
from ir.planbin import PlanWriter                        # noqa: E402
from ir.schema import load_package                       # noqa: E402

from ir.paths import ROOT, V14, NLIST_LIB, MIX_PDB, package   # noqa: E402


def read_pdb(path):
    box, names, xyz = None, [], []
    for line in open(path):
        if line.startswith("CRYST1"):
            box = [float(line[6:15]), float(line[15:24]), float(line[24:33])]
        elif line.startswith(("ATOM", "HETATM")):
            names.append(line[76:78].strip())
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(xyz, np.float64), np.asarray(box, np.float64), names


def reference(nl_lib, pos, box, typ, natoms, rcut, sel, ntypes, nsl):
    """v1.4 dpce_nlist_build: host in, host out."""
    f = nl_lib.dpce_nlist_build
    f.restype = ctypes.c_int
    f.argtypes = ([ctypes.c_void_p] * 3
                  + [ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
                     ctypes.c_int, ctypes.c_int]
                  + [ctypes.c_void_p] * 5)
    h_nl = np.zeros(natoms * nsl, np.int32)
    h_rij = np.zeros(natoms * nsl * 3, np.float64)
    h_nc = np.zeros(natoms, np.int32)
    h_ov = np.zeros(1, np.int32)
    rc = f(ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(box.ctypes.data),
           ctypes.c_void_p(typ.ctypes.data), natoms, rcut,
           ctypes.c_void_p(sel.ctypes.data), ntypes, nsl,
           ctypes.c_void_p(h_nl.ctypes.data), ctypes.c_void_p(h_rij.ctypes.data),
           ctypes.c_void_p(h_nc.ctypes.data), ctypes.c_void_p(h_ov.ctypes.data),
           ctypes.c_void_p(0))
    if rc != 0:
        raise RuntimeError("reference nlist rc=%d" % rc)
    return h_nl, h_rij, int(h_ov[0])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress-residual"
    coords, box3, names = read_pdb(os.path.join(V14, "input", "mix.pdb"))
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    box9 = np.diag(box3).reshape(1, 9)
    pos = np.ascontiguousarray(coords)
    box = np.ascontiguousarray(box9.reshape(3, 3))
    typ = np.ascontiguousarray(atypes.astype(np.int32))

    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    pl = Planner(ir, atypes.astype(np.int64))
    pl.ir = ir
    pl.build()
    out = os.path.join(ROOT, "results", "perf")
    os.makedirs(out, exist_ok=True)
    plan = os.path.join(out, "verify_plan_%s.bin" % tag)
    sea = os.path.join(out, "verify_se_a_%s.bin" % tag)
    PlanWriter(pl, T, ir["tensors"]).write(plan)
    counts = [int((atypes == t).sum()) for t in range(int(ir["geometry"]["type_count"]))]
    seabin.write(ir, sea, counts, natoms)

    g = ir["geometry"]
    nsl, M, ax = int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"])
    rcut, smth, ntypes, sel = seabin.nlist_params(ir)
    selc = np.ascontiguousarray(np.asarray(sel, dtype=np.int32))

    nl_lib = ctypes.CDLL(NLIST_LIB)
    chain = DeviceChain(sea, plan, os.path.join(pkg, "tensors.bin"), natoms, nsl, M, ax,
                        os.path.join(ROOT, "src", "generic"), atypes)

    # the real conformation, then a jittered one that moves atoms across cell and
    # rcut boundaries so the wrapping and re-selection paths are actually exercised
    rng = np.random.RandomState(20260921)
    cases = [("as-is", pos)]
    for k, amp in enumerate((0.05, 0.35)):
        shifted = pos + rng.uniform(-amp, amp, pos.shape)
        cases.append(("jitter %.2f A" % amp, np.ascontiguousarray(shifted)))
    # an atom deliberately pushed outside [0,L) so the wrap is not a no-op
    out_of_box = pos.copy()
    out_of_box[7] += box3
    cases.append(("atom outside the box", np.ascontiguousarray(out_of_box)))

    bad = 0
    for name, p in cases:
        r_nl, r_rij, r_ov = reference(nl_lib, p, box, typ, natoms, rcut, selc, ntypes, nsl)
        chain.run(p, box9, atypes)
        c_nl = chain.dump_nlist().ravel()
        c_rij = chain.dump_rij().reshape(-1)
        c_ov = chain.nlist_overflow()
        nl_ok = np.array_equal(r_nl, c_nl)
        ov_ok = (r_ov == c_ov)
        scale = max(float(np.abs(r_rij).max()), 1e-30)
        rij_rel = float(np.abs(r_rij - c_rij).max()) / scale
        # The index list must be identical -- it decides *which* atoms are neighbours,
        # and a wrong neighbour is a wrong force.  The displacements are the same
        # expression compiled in two translation units, so nvcc is free to contract
        # the FMA chain differently in each and the last few bits differ; measured
        # spread is ~5 ulp.  That is not an algorithmic difference, so it is checked
        # against a tolerance instead of demanding bit equality.  What actually
        # matters -- that the descriptor built from these numbers is right -- is the
        # end-to-end E/F/V comparison in g4_verify.py.
        real = int((r_nl >= 0).sum())
        status = "OK " if (nl_ok and ov_ok and rij_rel < 1e-14) else "FAIL"
        if status == "FAIL":
            bad += 1
        print("  %-22s %s  nlist_identical=%s  max rel|d rij|=%.2g (%.1f ulp)"
              "  real=%d/%d  ovf=%d/%d"
              % (name, status, nl_ok, rij_rel, rij_rel / 2.22e-16, real, natoms * nsl,
                 c_ov, r_ov))
        if not nl_ok:
            d = np.nonzero(r_nl != c_nl)[0]
            print("      first mismatches at %s: ref=%s got=%s"
                  % (d[:5], r_nl[d[:5]], c_nl[d[:5]]))
    print("  => %s" % ("all cases agree (indices exact, displacements to <1e-14 rel)"
                       if bad == 0 else "%d case(s) DIFFER" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
