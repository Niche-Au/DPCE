#!/usr/bin/env python
"""The device path must produce the same numbers as the host path -- in both atom orders.

  python tools/verify_dev_path.py [tag]

run_dev() is what the OpenMM adapter uses: coordinates arrive on the device, forces
leave on the device.  It differs from run() in the device-side wrap and in skipping the
force download, and both are places where a mistake is quiet.

The atom order matters more than it looks.  The plan bakes in the order it was built
for -- GatherByType stores positions into the type array -- and the two orders exercise
two different kernels:

  PDB order    O,H,H,O,...   a type's rows are scattered  -> strided row gather
  engine order all O, all H  a type's rows are one run    -> copy fast path

Every real caller feeds engine order, so testing only PDB order is how a broken fast
path reaches production.  That is not hypothetical: it is exactly how this file's first
version missed a missing type upload, and the same blind spot later let an unstable MD
through.  So each order gets its own pair of chains, and the energies across orders are
compared too -- the energy is a sum over atoms, so reordering must not change it.
"""
import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB                                    # noqa: E402
from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402


def run_order(label, coords, atypes, box9, natoms):
    """Host path vs device path for one atom order, on chains built for that order."""
    chain_h, _ = build_chain("v1" if len(sys.argv) < 2 else sys.argv[1], atypes, natoms)
    chain_d, _ = build_chain("v1" if len(sys.argv) < 2 else sys.argv[1], atypes, natoms)
    bad = 0
    out = []
    for name, c in coords:
        e_h, _ae, F_h, V_h = chain_h.run(c, box9, atypes)
        p = chain_d.to_device(np.ascontiguousarray(c, np.float64))
        e_d, _ae_d, F_d, V_d = chain_d.run_dev(p, box9, atypes)
        de = abs(e_h - e_d)
        dF = float(np.abs(F_h - F_d).max())
        dV = float(np.abs(V_h - V_d).max())
        ok = de < 1e-11 and dF < 1e-12 and dV < 1e-11
        if not ok:
            bad += 1
        print("  %-10s %-18s %s  dE=%.3g  max|dF|=%.3g  max|dV|=%.3g  E=%.9f"
              % (label, name, "OK " if ok else "FAIL", de, dF, dV, e_h))
        out.append(e_h)
    return bad, out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    coords, box3, names = read_pdb(MIX_PDB)
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    box9 = np.diag(box3).reshape(1, 9)

    rng = np.random.RandomState(20260921)
    ob = coords.copy()
    ob[11] += box3                     # outside [0,L): only the wrap can save this
    variants = [("as-is", coords),
                ("jitter", np.ascontiguousarray(coords + rng.uniform(-0.4, 0.4,
                                                                     coords.shape))),
                ("outside box", np.ascontiguousarray(ob))]

    bad = 0
    b, e_pdb = run_order("PDB", variants, atypes, box9, natoms)
    bad += b
    ec, et = engine_order(coords, atypes)
    ev = [(n, np.ascontiguousarray(c[np.argsort(atypes, kind="stable")], np.float64))
          for n, c in variants]
    b, e_eng = run_order("engine", ev, et, box9, natoms)
    bad += b

    for (n, _), a, b_ in zip(variants, e_pdb, e_eng):
        if abs(a - b_) > 1e-9:
            print("  ORDER-DEPENDENT ENERGY for %s: PDB %.9f vs engine %.9f" % (n, a, b_))
            bad += 1
    print("  => %s" % ("both paths agree in both orders" if bad == 0
                       else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
