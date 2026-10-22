#!/usr/bin/env python
"""Does any configuration ever put more neighbours in a type block than `sel` allows?

  python tools/check_sel.py

`sel` is a hard cap: the model has exactly `sel[b]` slots for neighbours of type b, and
the descriptor sums over whatever is in them.  If a configuration ever has more than
`sel[b]` neighbours of that type inside the cutoff, the extra ones are dropped -- and
nothing reports it.  The neighbour list has an overflow flag, but it fires on the
*shared-memory candidate capacity* (1024), which is a different and much larger bound.

The water model is `sel = [46, 92]`, and a room-temperature configuration uses 87.9 of
the 138 slots, so the margin is not large.  Higher temperature and higher pressure both
push the neighbour count up, and this project is a phase diagram -- so the question is
not academic.

The count is done in numpy from coordinates alone (minimum image, exact), on
configurations produced by the *stock* engine, so neither the count nor the trajectory
depends on the code being checked.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import MIX_PDB, ROOT                      # noqa: E402

# `import *` is only legal at module level, so these live here rather than inside the
# function that uses them.
from openmm import *                                    # noqa: E402,F403
from openmm.app import *                                # noqa: E402,F403
from openmm.unit import *                               # noqa: E402,F403
from OpenMMDeepmdPlugin import DeepPotentialModel       # noqa: E402

# The water model's per-type slot counts, in type order.  Kept here rather than read
# from the IR so the check is independent of the thing it is checking.
SEL = [46, 92]
RCUT = 6.0
TYPE_OF = {"O": 0, "H": 1}

CONDITIONS = [
    ("220 K,    1 bar (ice side)", 220.0, 1.0),
    ("262.5 K,  1 bar (baseline)", 262.5, 1.0),
    ("300 K,    1 bar", 300.0, 1.0),
    ("400 K,    1 bar", 400.0, 1.0),
    ("500 K,    1 bar", 500.0, 1.0),
    ("262.5 K,  5 kbar", 262.5, 5000.0),
    ("262.5 K, 20 kbar", 262.5, 20000.0),
    ("400 K,   20 kbar", 400.0, 20000.0),
]
EQ = int(os.environ.get("EQ", "2000"))
PROD = int(os.environ.get("PROD", "4000"))
EVERY = int(os.environ.get("EVERY", "200"))


def count_by_type(coords, box, types, rcut, chunk=384):
    """Per-atom neighbour count within `rcut`, split by neighbour element type.

    Minimum image against a general (triclinic) box, so it is exact for the NPT cells
    this runs on.  Chunked over centres: the full (N, N, 3) difference is 161 MB.
    """
    n = len(coords)
    inv = np.linalg.inv(box)
    out = np.zeros((n, len(SEL)), np.int64)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d = coords[a:b, None, :] - coords[None, :, :]
        f = d @ inv
        f -= np.round(f)
        d = f @ box
        r = np.sqrt((d * d).sum(axis=-1))
        near = (r < rcut) & (r > 1e-9)
        for t in range(len(SEL)):
            out[a:b, t] = (near & (types[None, :] == t)).sum(axis=1)
    return out


def run_one(T, P, seed):
    model = os.environ.get("DPCE_GRAPH", os.path.join(ROOT, "models", "graph-compress.pb"))
    pdb = PDBFile(MIX_PDB)
    box = pdb.topology.getPeriodicBoxVectors()
    names = [a.element.symbol if a.element is not None else "O"
             for a in pdb.topology.atoms()]
    types = np.asarray([TYPE_OF.get(s, 0) for s in names], np.int32)

    dp = DeepPotentialModel(model)
    dp.setUnitTransformCoefficients(10.0, 964.8792534459, 96.48792534459)
    system = dp.createSystem(pdb.topology)
    system.addForce(MonteCarloAnisotropicBarostat((P, P, P) * bar, T * kelvin))
    integ = LangevinMiddleIntegrator(T * kelvin, 1.0 / picosecond, 0.001 * picoseconds)
# OpenMM's System defaults to a RECTANGULAR box, so a triclinic cell has to be
    # installed as the System default before the Context is built.  Unconditional:
    # a no-op for a rectangular cell, and a conditional version just moves the trap.
    system.setDefaultPeriodicBoxVectors(box[0], box[1], box[2])
    ctx = Context(system, integ, Platform.getPlatformByName("CUDA"),
                  {"CudaDeviceIndex": "0", "Precision": "mixed"})
    ctx.setPeriodicBoxVectors(box[0], box[1], box[2])
    ctx.setPositions(pdb.getPositions())
    ctx.setVelocitiesToTemperature(T * kelvin, seed)
    integ.step(EQ)

    worst = np.zeros(len(SEL), np.int64)
    nframes = 0
    for _ in range(PROD // EVERY):
        integ.step(EVERY)
        st = ctx.getState(getPositions=True)
        c = np.asarray(st.getPositions().value_in_unit(angstrom)).reshape(-1, 3)
        bx = np.asarray(st.getPeriodicBoxVectors().value_in_unit(angstrom))
        worst = np.maximum(worst, count_by_type(c, bx, types, RCUT).max(axis=0))
        nframes += 1
    vol = np.prod(np.diagonal(bx))
    return worst, nframes, vol


def main():
    print("=== sel check: water model, sel = %s, rcut = %.1f A" % (SEL, RCUT))
    print("    (counted in numpy from stock-engine configurations; "
          "EQ=%d PROD=%d every=%d)" % (EQ, PROD, EVERY))
    print()
    print("  %-28s %8s %8s   %s" % ("condition", "O nbrs", "H nbrs", "verdict"))
    worst_all = np.zeros(len(SEL), np.int64)
    bad = []
    # DPCE_SEL_FILTER selects conditions by substring, so the tightest one can be
    # sampled far more heavily without re-running the easy ones.
    want = os.environ.get("DPCE_SEL_FILTER", "")
    conds = [c for c in CONDITIONS if want in c[0]] if want else CONDITIONS
    for i, (label, T, P) in enumerate(conds):
        t0 = time.perf_counter()
        w, nf, vol = run_one(T, P, 1000 + i)
        worst_all = np.maximum(worst_all, w)
        over = [b for b in range(len(SEL)) if w[b] > SEL[b]]
        verdict = "OK" if not over else "OVERFLOW type %s" % over
        if over:
            bad.append((label, w))
        print("  %-28s %8d %8d   %s   (%.0f s, %d frames, V=%.0f A^3)"
              % (label, w[0], w[1], verdict, time.perf_counter() - t0, nf, vol))
    print()
    print("  worst over all conditions:  O %d / %d      H %d / %d"
          % (worst_all[0], SEL[0], worst_all[1], SEL[1]))
    margin = [SEL[b] - worst_all[b] for b in range(len(SEL))]
    print("  remaining margin:           O %d          H %d" % (margin[0], margin[1]))
    if bad:
        print()
        print("  !! OVERFLOW in: %s" % ", ".join(l for l, _ in bad))
        print("  !! Neighbours beyond sel are dropped silently and the energy is wrong.")
        return 1
    print()
    print("  VERDICT: no condition exceeded sel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
