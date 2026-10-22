#!/usr/bin/env python
"""Attribute the device-resident chain's time to its five stages.

  python tools/perf_chain.py [tag] [n_iter]

Times cumulative prefixes (nlist; nlist+forward; ...; the whole chain) and differences
them.  Timing each stage with a synchronize between them would be easier but wrong:
it would drain the pipeline at every boundary and measure something the production
chain never does.  The whole chain is asynchronous and ends in one sync, so the
prefix differences are the honest split.

Also reports the same chain against the v1.4 hand-written fast path, which is the
comparison the G4 exit criterion is about ("旧模型性能回退超过负责人门槛").  That path
runs the old compressed model only, so it is the floor for v1, not for newC.
"""
import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.perf_round import build_chain, read_pdb, engine_order  # noqa: E402

from ir.paths import ROOT, V14, V14_LIB, V14_CBIN, MIX_PDB, GENERIC_LIB_DIR  # noqa: E402


def v14_fast(coords, box9, atypes, natoms, warm=200, rounds=3, per=200):
    """The v1.4 hand-written fast path, same scope: coordinates in, E/F/V out."""
    class ModelOpts(ctypes.Structure):
        _fields_ = [("manifest_path", ctypes.c_char_p), ("weights_path", ctypes.c_char_p),
                    ("device_index", ctypes.c_int32), ("cuda_context", ctypes.c_void_p),
                    ("cuda_stream", ctypes.c_void_p), ("precision", ctypes.c_int),
                    ("reduce", ctypes.c_int), ("energy_dtype", ctypes.c_int),
                    ("force_dtype", ctypes.c_int), ("virial_dtype", ctypes.c_int),
                    ("natoms", ctypes.c_int32), ("types", ctypes.POINTER(ctypes.c_int32)),
                    ("reserved_bytes", ctypes.c_size_t), ("abi_version", ctypes.c_uint32)]

    class Inp(ctypes.Structure):
        _fields_ = [("positions", ctypes.POINTER(ctypes.c_double)),
                    ("box", ctypes.POINTER(ctypes.c_double)), ("natoms", ctypes.c_int32),
                    ("include_energy", ctypes.c_int32), ("include_force", ctypes.c_int32),
                    ("include_virial", ctypes.c_int32)]

    class Out(ctypes.Structure):
        _fields_ = [("energy", ctypes.POINTER(ctypes.c_double)),
                    ("forces", ctypes.POINTER(ctypes.c_double)),
                    ("virial", ctypes.POINTER(ctypes.c_double))]

    lib = ctypes.CDLL(os.path.join(V14, "src", "runtime", "libdpce.so"))
    lib.dpce_create.restype = ctypes.c_int
    lib.dpce_create.argtypes = [ctypes.POINTER(ModelOpts), ctypes.POINTER(ctypes.c_void_p)]
    lib.dpce_eval_host.restype = ctypes.c_int
    lib.dpce_eval_host.argtypes = [ctypes.c_void_p, ctypes.POINTER(Inp),
                                   ctypes.POINTER(Out)]
    lib.dpce_destroy.restype = ctypes.c_int
    lib.dpce_destroy.argtypes = [ctypes.c_void_p]

    order = np.argsort(atypes, kind="stable")          # the fast path wants sorted types
    c = np.ascontiguousarray(coords[order], np.float64)
    t = np.ascontiguousarray(atypes[order], np.int32)
    b = np.ascontiguousarray(np.asarray(box9, np.float64).reshape(9))
    opts = ModelOpts()
    opts.manifest_path = os.path.join(V14, "export", "model.cbin").encode()
    opts.weights_path = b""
    opts.device_index = 0
    opts.precision = 0
    opts.reduce = 0
    opts.energy_dtype = opts.force_dtype = opts.virial_dtype = 0
    opts.natoms = natoms
    opts.types = t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    opts.reserved_bytes = 0
    opts.abi_version = (0 << 16) | (1 << 8) | 0
    ctx = ctypes.c_void_p()
    if lib.dpce_create(ctypes.byref(opts), ctypes.byref(ctx)) != 0:
        raise RuntimeError("v1.4 dpce_create failed")
    inp = Inp(c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
              b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), natoms, 1, 1, 1)
    # The engine writes a PER-ATOM energy into this buffer; the total is the sum.
    # Reading element 0 instead of the sum is a plausible-looking wrong answer
    # (-1.375 instead of -286.391), so the buffer is sized n exactly as the
    # official bench does it.
    e = np.zeros(natoms, np.float64)
    F = np.zeros(natoms * 3, np.float64)
    Vv = np.zeros(9, np.float64)
    out = Out(e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
              F.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
              Vv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    for _ in range(warm):
        lib.dpce_eval_host(ctx, ctypes.byref(inp), ctypes.byref(out))
    means = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(per):
            lib.dpce_eval_host(ctx, ctypes.byref(inp), ctypes.byref(out))
        means.append((time.perf_counter() - t0) / per * 1e3)
    lib.dpce_destroy(ctx)
    return means, float(e.sum()), float(np.abs(F.reshape(natoms, 3)).max())


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress-residual"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    coords, box3, names = read_pdb(os.path.join(V14, "input", "mix.pdb"))
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)   # what every real caller feeds
    box9 = np.diag(box3).reshape(1, 9)

    chain, build_ms = build_chain(tag, atypes, natoms)
    print("=== %s chain stage profile (%d iterations, build %.0f ms) ==="
          % (tag, iters, build_ms))
    chain.run(coords, box9, atypes)
    for _ in range(100):
        chain.run(coords, box9, atypes)

    stages, before, after = chain.profile(coords, box9, n=iters, warm=100, atypes=atypes)
    total = sum(stages)
    print("  full chain, host-timed: %.4f ms before, %.4f ms after "
          "(a gap here means the node drifted during the profile)" % (before, after))
    print("  %-22s %10s %8s" % ("stage", "ms", "% of chain"))
    for name, ms in zip(chain._STAGES, stages):
        print("  %-22s %10.4f %7.1f%%" % (name, ms, ms / total * 100))
    print("  %-22s %10.4f" % ("TOTAL (event-attributed)", total))

    if tag == "v1":
        means, e14, f14 = v14_fast(coords, box9, atypes, natoms)
        v = float(np.mean(means))
        e_ir, _ae, F_ir, _V = chain.run(coords, box9)
        print("\n  v1.4 hand-written fast path  %10.4f ms  (spread %.2f%%)"
              % (v, (max(means) - min(means)) / v * 100))
        print("  IR chain / v1.4 fast path    %10.4f x  (>1 means the IR path regressed)"
              % (total / v))
        print("  E: v1.4=%.9f  IR=%.9f   |F|max: v1.4=%.9f  IR=%.9f"
              % (e14, e_ir, f14, float(np.abs(F_ir).max())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
