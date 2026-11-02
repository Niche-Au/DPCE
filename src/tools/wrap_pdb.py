#!/usr/bin/env python
"""Rewrite an existing PDB so its molecules sit inside the cell it declares.

    python src/tools/wrap_pdb.py <input.pdb> <output.pdb>

Reads one PDB and writes another.  Nothing is simulated, no engine is started, and the
input file is not modified; the coordinates come out with every molecule whole and
centred in the triclinic cell, instead of the a x b*sin(gamma) x c_z prism that
getState(enforcePeriodicBox=True) produces.

The input is copied to a scratch directory before it is read, because loading a
structure can normalise duplicate atom names next to the file -- and the directory
being read from is the caller's, which this tool does not write to.

Exit status is 0 on success, 2 on a usage error, 1 when the input has no periodic box.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np                                                  # noqa: E402
from openmm import unit                                             # noqa: E402
from openmm.app import PDBFile                                      # noqa: E402

import dpce                                                         # noqa: E402


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    source, target = sys.argv[1], sys.argv[2]
    if not os.path.isfile(source):
        raise SystemExit("no such file: %s" % source)
    if os.path.abspath(source) == os.path.abspath(target):
        raise SystemExit("input and output are the same file; give the output a new name")

    scratch = tempfile.mkdtemp(prefix="wrap_pdb_")
    try:
        copy = os.path.join(scratch, os.path.basename(source))
        shutil.copy2(source, copy)
        pdb = dpce.DPCE.structure(copy)
        top = pdb.topology
        if top.getPeriodicBoxVectors() is None:
            raise SystemExit("%s has no CRYST1 record; there is no cell to wrap into"
                             % source)
        before = np.asarray(pdb.getPositions().value_in_unit(unit.nanometer))
        wrapped = dpce.wrap_molecules(top, pdb.getPositions())
        after = np.asarray(wrapped.value_in_unit(unit.nanometer))
        moved = int((np.abs(after - before).max(axis=1) > 1e-9).sum())
        PDBFile.writeFile(top, wrapped, open(target, "w"))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    print("read    %s" % source)
    print("atoms   %d   molecules %d   moved %d"
          % (len(after), len(list(top.residues())), moved))
    print("wrote   %s" % target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
