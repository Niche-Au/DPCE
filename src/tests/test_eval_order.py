#!/usr/bin/env python
"""Does eval() give back the caller's atom order?

    python src/tests/test_eval_order.py [tag] [structure]

Why a file of its own.  Every other check in this package is permutation-invariant: the
energy is a sum over atoms, `max|F|` is the same set of numbers in a different order, and
the temperature and the density are statistics.  So an engine that permutes its per-atom
outputs passes all of them -- and it did, through four rounds of testing that included
real MD, until someone compared forces atom by atom against a reference.

This is the one check that asks the question the others cannot: is `F[i]` the force on
the atom at index `i`?

**The verdict is a permutation, not a comparison.**  Evaluating the same system with its
atoms relabelled changes the order the engine sums in, and at fp32 that moves every force
by ~1e-4 relative -- far more than any tolerance worth writing, and far less than a
permutation.  So the check does not ask whether two arrays are close.  It asks which row
of the reference each returned row came from, and whether that mapping is the one the
relabelling called for.  That is a discrete question with an unambiguous answer.

The relabelling used for the verdict swaps two atoms that share a type.  It leaves the
type pattern unchanged, so a correct implementation returns those two rows exchanged and
every other row where it was; an implementation that forgets to un-sort returns the array
untouched, because the engine's grouped order is the same either way.  A full reversal is
run too, as a second, coarser view.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # <pkg>/src/tests
SRC = os.path.dirname(HERE)                                # <pkg>/src
ROOT = os.path.dirname(SRC)                                # <pkg>
sys.path.insert(0, SRC)

from dpce import DPCE                                    # noqa: E402
from openmm.unit import nanometer                        # noqa: E402


def _vecq_to_a(q):
    """An OpenMM Quantity wrapping Vec3s -> an (n, 3) float array in Angstrom.

    This binding hands back a list of Vec3, not an array, so `value_in_unit(...) * 10`
    is a TypeError.
    """
    v = q.value_in_unit(nanometer)
    return np.array([[p.x, p.y, p.z] for p in v], np.float64) * 10.0


def source_of(reference, got):
    """For each row of `got`, the index of the row of `reference` it came from.

    Nearest row under the Euclidean metric, via the |a-b|^2 expansion so the 2592x2592
    matrix is the only thing materialised.
    """
    a = (reference ** 2).sum(1)[:, None]
    b = (got ** 2).sum(1)[None, :]
    return np.argmin(a + b - 2.0 * reference @ got.T, axis=0)


def check(label, f0, d0, perm, f1, d1):
    got_f = source_of(f0, f1)
    got_d = source_of(d0, d1)
    ok_f = np.array_equal(got_f, perm)
    ok_d = np.array_equal(got_d, perm)
    n_wrong = int((got_f != perm).sum())
    print("  %-26s forces %s   descriptor %s%s"
          % (label, "PASS" if ok_f else "FAIL", "PASS" if ok_d else "FAIL",
             "" if ok_f else "   (%d of %d atoms wrong)" % (n_wrong, len(perm))))
    if not ok_f:
        # Show what actually happened at the first few positions -- for the common
        # failure (no un-sorting at all) this reads as the identity permutation.
        print("      returned  F[0:6] came from reference rows %s" % list(got_f[:6]))
        print("      expected  perm[0:6]                        %s" % list(perm[:6]))
    return ok_f and ok_d


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "graph-compress"
    struct = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "input", "mix.pdb")

    pdb = DPCE.structure(struct)
    coords = _vecq_to_a(pdb.getPositions())
    box3 = _vecq_to_a(pdb.topology.getPeriodicBoxVectors())
    names = [a.element.symbol for a in pdb.topology.atoms()]

    dp = DPCE(os.path.join(ROOT, "models", tag + ".pb"), pdb=struct)
    at = dp.atypes(names)
    n = len(names)

    e0, f0, v0, d0 = dp.eval(coords, box3, at, want_descriptor=True)

    print("%s  %s  natoms=%d" % (tag, os.path.basename(struct), n))

    # Swap two atoms of the same type.  The engine's grouped order is unchanged, so with
    # a correct un-sort exactly those two force rows trade places; without one, nothing
    # moves at all.
    h = np.where(at == at.max())[0]
    swap = np.arange(n)
    swap[h[0]], swap[h[-1]] = swap[h[-1]], swap[h[0]]
    e1, f1, v1, d1 = dp.eval(coords[swap], box3, at[swap], want_descriptor=True)
    ok = [check("same-type swap", f0, d0, swap, f1, d1)]

    # And a full reversal, as a coarser second view of the same thing.
    rev = np.arange(n)[::-1].copy()
    e2, f2, v2, d2 = dp.eval(coords[rev], box3, at[rev], want_descriptor=True)
    ok.append(check("full reversal", f0, d0, rev, f2, d2))

    # A relabelling cannot change these.  Loose on purpose: the sum order changed, so
    # these agree to the engine's own fp32 rounding and no further.
    for label, a, b in (("energy", e0, e1), ("virial", v0, v1),
                        ("energy", e0, e2), ("virial", v0, v2)):
        # np.max throughout: the virial is 3x3, and `max`/`abs` on it are ambiguous.
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        scale = max(float(np.max(np.abs(a))), 1.0)
        rel = float(np.max(np.abs(a - b))) / scale
        print("  %-26s %s  (rel %.2e)"
              % (label + " unchanged", "PASS" if rel < 1e-4 else "FAIL", rel))

    if not all(ok):
        print()
        print("  Per-atom output is not coming back in the caller's order.  Passing")
        print("  atypes must restore it -- see the Atom order section of DPCE.eval's")
        print("  docstring.  Note that the energy and virial checks above still pass:")
        print("  this is invisible to every permutation-invariant quantity, which is")
        print("  exactly why this file exists.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
