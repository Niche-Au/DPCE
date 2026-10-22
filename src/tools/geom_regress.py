#!/usr/bin/env python
"""Tiny geometry regression against the REAL kernels, with the criterion written right.

The previous attempt at this compared every stored `rij` against the minimum image.  That
is the wrong criterion: the engine deliberately stores MORE than one image per pair --
every image inside the build radius is a candidate, and the mask filters by the current
distance.  Comparing each entry against "the" minimum image reports differences of a whole
box length that mean nothing.

The criterion that matters for correctness is the other direction:

    every pair that is inside rcut right now must be PRESENT in the list

because a missing pair is a missing interaction.  A stored pair that is outside rcut is
harmless (the mask drops it), and a stored pair carrying a redundant image is harmless as
long as the correct one is also there.

So this walks the geometry, computes the true neighbour set independently, and checks
containment -- over box deformations, with and without the atoms carried along.
"""
import ctypes
import itertools
import os
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SRC)
from ir.paths import read_plan_dir, se_a_bin                  # noqa: E402

LIB = os.path.join(_SRC, "generic", "libdpce_se_a.so")
TAG = "graph-compress"
RCUT = 6.0
NAT = 6
VP = ctypes.c_void_p


def diag(L):
    b = np.zeros(9)
    b[0] = b[4] = b[8] = L
    return b


def to_H(box9):
    return np.diag(np.array([box9[0], box9[4], box9[8]]))


def true_pairs(pos, H):
    """set of (i, j) with |r_ij| < rcut under the minimum image"""
    out = set()
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i == j:
                continue
            r = pos[j] - pos[i]
            d = min(np.linalg.norm(r + H @ np.asarray(n, float))
                    for n in itertools.product((-1, 0, 1), repeat=3))
            if d < RCUT:
                out.add((i, j))
    return out


class Eng(object):
    def __init__(self):
        self.rt = ctypes.CDLL("libcudart.so")
        self.rt.cudaMalloc.argtypes = [ctypes.POINTER(VP), ctypes.c_size_t]
        self.rt.cudaMemcpy.argtypes = [VP, VP, ctypes.c_size_t, ctypes.c_int]
        L = ctypes.CDLL(LIB)
        self.L = L
        L.dpce_se_a_create.restype = VP
        L.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        L.dpce_se_a_error.restype = ctypes.c_char_p
        L.dpce_se_a_set_types.argtypes = [VP, VP]
        L.dpce_se_a_nlist_dev.restype = ctypes.c_int
        L.dpce_se_a_nlist_dev.argtypes = [VP, VP, VP, VP]
        L.dpce_se_a_dnlist.restype = VP
        L.dpce_se_a_dnlist.argtypes = [VP]
        h = L.dpce_se_a_create(se_a_bin(TAG).encode(),
                               os.path.join(read_plan_dir(TAG), "tensors.bin").encode(), NAT)
        if not h:
            raise RuntimeError(L.dpce_se_a_error())
        self.h = h
        self.nsl = 138
        self.dty = self._up(np.zeros(NAT, np.int32))

    def _up(self, a):
        d = VP()
        a = np.ascontiguousarray(a)
        self.rt.cudaMalloc(ctypes.byref(d), a.nbytes)
        self.rt.cudaMemcpy(d, a.ctypes.data_as(VP), a.nbytes, 1)
        return d

    def nlist(self, pos, box9):
        dpos = self._up(pos)
        rc = self.L.dpce_se_a_nlist_dev(self.h, dpos, box9.ctypes.data_as(VP), self.dty)
        if rc != 0:
            raise RuntimeError(self.L.dpce_se_a_error())
        buf = (ctypes.c_char * (NAT * self.nsl * 4))()
        self.rt.cudaMemcpy(buf, VP(self.L.dpce_se_a_dnlist(self.h)),
                           NAT * self.nsl * 4, 2)
        return np.frombuffer(buf, np.int32).reshape(NAT, self.nsl)


def main():
    eng = Eng()
    print("natoms=%d skin=%s" % (NAT, os.environ.get("DPCE_SKIN", "0")))
    pos = np.ascontiguousarray(
        np.array([[7.0, 7.0, 7.0], [0.1, 7.0, 7.0], [7.0, 1.4, 7.0],
                  [12.0, 12.0, 12.0], [3.3, 7.0, 7.0], [7.0, 3.9, 7.0]]), np.float64)

    fails = 0
    for name, f in (("14.0", 1.0), ("13.86", 0.99), ("13.72", 0.98),
                    ("13.3", 0.95), ("14.28", 1.02)):
        L = 14.0 * f
        for carry in (True, False):
            p = pos * f if carry else pos
            box9 = diag(L)
            H = to_H(box9)
            want = true_pairs(p, H)
            nl = eng.nlist(p, box9)
            got = set()
            for i in range(NAT):
                for s in range(eng.nsl):
                    j = int(nl[i, s])
                    if j >= 0:
                        got.add((i, j))
            missing = want - got
            tag = "atoms scaled" if carry else "atoms fixed "
            ok = not missing
            if not ok:
                fails += 1
            print("  box %-6s %s  want=%-3d got=%-3d  %s%s"
                  % (name, tag, len(want), len(got),
                     "OK" if ok else "MISSING %d" % len(missing),
                     "" if ok else "   <- a pair inside rcut is absent"))
    print()
    print("=== %s ===" % ("every pair inside rcut was listed, in every case"
                          if not fails else "%d CASE(S) MISS A PAIR" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
