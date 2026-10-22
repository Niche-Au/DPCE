#!/usr/bin/env python
"""Write the toy three-element dataset through dpdata, not by hand.

The hand-rolled version of this produced a directory that looked right -- correct
shapes, correct dtypes, correct type.raw -- and made `dp train` die with
`Expected begin[1] in [0, 24], but got 224649544`, i.e. an index that is not an index.
Guessing at an on-disk format is a bad use of time when the library that owns the
format is installed; `dpdata` writes exactly what `dp train` reads.

  python tools/make_toy_dpdata.py [workdir]
"""
import os
import shutil
import sys

import numpy as np

TYPE_MAP = ["Cu", "Ag", "Au"]
N_PER_TYPE = 8
NFRAMES = 12
BOX = 14.0
RCUT = 5.0

_PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import dpdata

    wd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_PKG, "results", "toy3")
    out = os.path.join(wd, "data")
    if os.path.exists(out):
        shutil.rmtree(out)

    natoms = N_PER_TYPE * len(TYPE_MAP)
    side = int(np.ceil(natoms ** (1.0 / 3.0)))
    grid = np.stack(np.meshgrid(*([np.arange(side)] * 3), indexing="ij"),
                    -1).reshape(-1, 3)[:natoms].astype(np.float64)
    base = grid * (BOX / side)
    atom_types = np.repeat(np.arange(len(TYPE_MAP)), N_PER_TYPE).astype(int)

    rng = np.random.default_rng(20260922)
    cells = np.tile(np.eye(3) * BOX, (NFRAMES, 1, 1))
    coords = np.stack([base + rng.normal(0, 0.15, base.shape) for _ in range(NFRAMES)])
    energies = rng.normal(0.0, 1.0, NFRAMES)
    forces = rng.normal(0.0, 0.1, (NFRAMES, natoms, 3))

    ls = dpdata.LabeledSystem()
    ls.data = {
        "atom_names": TYPE_MAP,
        "atom_numbs": [N_PER_TYPE] * len(TYPE_MAP),
        "atom_types": atom_types,
        "cells": cells,
        "coords": coords,
        "energies": energies,
        "forces": forces,
        "orig": np.zeros(3, dtype=int),
    }
    ls.to("deepmd/npy", out)
    print("=== toy dataset written to %s" % out)
    print("  type_map %s  natoms %d  frames %d" % (TYPE_MAP, natoms, NFRAMES))
    print("  files: %s" % sorted(os.listdir(out)))
    print("  set.000: %s" % sorted(os.listdir(os.path.join(out, "set.000"))))


if __name__ == "__main__":
    main()
