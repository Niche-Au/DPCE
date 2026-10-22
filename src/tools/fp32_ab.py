#!/usr/bin/env python
"""The fp64 engine and the fp32 engine, same box, same model, same code path.

    python tools/fp32_ab.py [tag] [iters] [--ref TREE] [--verify-only]

Answers one question and only one: does dropping the compute dtype to fp32 buy what the
mixed-precision graph buys, or does it compound with what this engine already does?

It is deliberately one process with one chain per engine, alternating.  Two processes
measured one after the other on a shared card measure the card's mood as much as the
engines -- the numbers this replaces were taken that way and disagreed with themselves
by 2x.

The two engines are found by their *library*, not by configuration: the fp64 side is
whichever tree `--ref` names (an fp64 build of this package, e.g. a `cp -a` of
# this tree rebuilt with DPCE_FP=double) untouched
reference), the fp32 side is this tree.  Each library reports its own dtype through
dpce_se_a_elem_size(), each fitting net is the artifact matching that dtype, and the
script refuses to run if the two sides turn out to be the same dtype -- which is the
mistake that would otherwise produce a very clean 1.00x.

Correctness comes first and is not optional: a chain that is fast and wrong is worse
than the one it replaces.
"""
import ctypes
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir import paths                                              # noqa: E402
from ir.paths import atypes_from_names                            # noqa: E402
from ir.torch_backend import load_ir_package                      # noqa: E402
from ir.torch_chain import TorchChain, engine_dtype               # noqa: E402
from tools.perf_round import read_pdb, engine_order               # noqa: E402

EV_TO_MEV = 1000.0
DNN_MB_POL_RMSE_MEV = 45.0
# ancestor-figure references, from the same card (RTX 4090D, 2592-atom water)
REF_STOCK_FP64 = 15.63
REF_OURS_FP64 = 8.85
REF_STOCK_MIXED = 4.25


def side(name, tree, tag, atypes, natoms, n_slots, M, axis, ir, T):
    """One engine, built out of `tree`."""
    lib_dir = os.path.join(tree, "src", "generic")
    sea = os.path.join(tree, "results", "plan", tag, "se_a.bin")
    tens = os.path.join(tree, "results", "ir", "%s.dpce" % tag, "tensors.bin")
    if not os.path.exists(sea) or not os.path.exists(tens):
        raise SystemExit("%s: no %s under %s" % (name, tag, tree))
    dt = engine_dtype(lib_dir)
    # the artifact is per-dtype and lives beside its engine: the fp64 build keeps the
    # historical name, the fp32 build carries the suffix
    art = os.path.join(tree, "results", "perf",
                       "aoti_%s%s.pt2" % (tag, "" if dt == torch.float64 else "_f32"))
    ch = TorchChain(sea, tens, natoms, n_slots, M, axis, ir, T, atypes,
                    lib_dir=lib_dir, aoti_path=art if os.path.exists(art) else None)
    return ch, dt, (art if os.path.exists(art) else "(eager -- artifact missing)")


def host_time(fn, n):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def main():
    args = sys.argv[1:]
    verify_only = "--verify-only" in args
    args = [a for a in args if a != "--verify-only"]
    ref = os.environ.get("DPCE_FP64_TREE")
    pos_args = []
    i = 0
    while i < len(args):
        if args[i] == "--ref":
            ref = args[i + 1]
            i += 2
        elif args[i].startswith("--ref="):
            ref = args[i].split("=", 1)[1]
            i += 1
        else:
            pos_args.append(args[i])
            i += 1
    if not ref or not os.path.isdir(ref):
        print("the fp64 reference tree must be named, either with --ref or with "
              "DPCE_FP64_TREE: it is a copy of this package rebuilt with "
              "DPCE_FP=double (see docs/附录/复现指南.md).  There is deliberately no "
              "default -- an absolute path baked into the source is the first thing "
              "to break when the tree moves.")
        return 2

    tag = pos_args[0] if pos_args else "graph-compress"
    iters = int(pos_args[1]) if len(pos_args) > 1 else 100

    coords, box3, names = read_pdb(paths.MIX_PDB)
    natoms = len(names)
    ir, T = load_ir_package(paths.package(tag))
    g = ir["geometry"]
    n_slots, M, axis = int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"])
    atypes = atypes_from_names(names, ir["model"]["type_map"])
    coords, atypes = engine_order(coords, atypes)
    box = np.ascontiguousarray(np.diag(box3).reshape(9), np.float64)

    print("=== fp32 engine vs fp64 engine ===")
    print("    model    : %s   (%d atoms)" % (tag, natoms))
    print("    fp64 tree: %s" % ref)
    print("    fp32 tree: %s" % paths.ROOT)

    a, dt_a, art_a = side("fp64", ref, tag, atypes, natoms, n_slots, M, axis, ir, T)
    b, dt_b, art_b = side("fp32", paths.ROOT, tag, atypes, natoms, n_slots, M, axis, ir, T)
    print("    engine A : float%d   %s" % (dt_a.itemsize * 8, art_a))
    print("    engine B : float%d   %s" % (dt_b.itemsize * 8, art_b))
    if dt_a == dt_b:
        raise SystemExit(
            "both sides are float%d -- one of the trees is not the fp32 build, and the "
            "ratio below would be 1.00x for the wrong reason" % (dt_a.itemsize * 8))

    is_fp64 = dt_b == torch.float64
    pos = np.ascontiguousarray(coords, np.float64)
    pa = a.to_dev(pos)
    pb = b.to_dev(pos)
    ea, _ae, Fa, Va = a.run_dev(pa, box)
    eb, _ae, Fb, Vb = b.run_dev(pb, box)
    torch.cuda.synchronize()

    Fa = np.asarray(Fa, np.float64)
    Fb = np.asarray(Fb, np.float64)
    dF = Fb - Fa                                                    # eV/A
    rms_a = float(np.sqrt(np.mean(Fa ** 2)))
    rms_d = float(np.sqrt(np.mean(dF ** 2)))
    print()
    print("--- correctness, B - A, one equilibrated frame ---")
    print("    dE                  %+.6e eV" % (eb - ea))
    print("    max|dF|             %.6e meV/A" % (np.abs(dF).max() * EV_TO_MEV))
    print("    rms|dF|             %.6e meV/A" % (rms_d * EV_TO_MEV))
    print("    rms(dF)/rms(F)      %.6e" % (rms_d / rms_a))
    print("    rms(F)              %.6e meV/A" % (rms_a * EV_TO_MEV))
    dV = np.abs(np.asarray(Vb, np.float64) - np.asarray(Va, np.float64))
    Vmax = max(abs(np.asarray(Va, np.float64)).max(), 1e-30)
    print("    max|dV|             %.6e meV   (%.3e relative to max|V| %.4g)"
          % (dV.max() * EV_TO_MEV, dV.max() / Vmax, Vmax))
    print("    the model's own force error is ~%.0f meV/A, so the two engines are"
          % DNN_MB_POL_RMSE_MEV)
    print("    %.0f x closer to each other than either is to the physics."
          % (DNN_MB_POL_RMSE_MEV / (rms_d * EV_TO_MEV)))
    # The virial is in the acceptance test as well as the forces.  It is written through
    # a separate destination buffer, and a dtype mismatch there produces a virial wrong by
    # many orders while every force stays correct -- which is exactly what happened once.
    # dtype-appropriate limits, printed against the measured values.  The force limit is
    # the model's own error three orders down; a correct fp32 chain sits ~1e-2 meV/A
    # (5e-6 of |F|max) and a broken one sits at thousands, so the door is wide enough to
    # pass an honest engine and nowhere near wide enough to hide a wrong one.
    lim_rel, lim_f, lim_v = ((1e-5, DNN_MB_POL_RMSE_MEV / 1000.0, 1e-4) if not is_fp64
                             else (1e-9, 1e-6, 1e-9))
    print("    limits (float%d)     rel %.0e   max|dF| %.1e meV/A   virial rel %.0e"
          % (dt_b.itemsize * 8, lim_rel, lim_f, lim_v))
    ok = (rms_d / rms_a) < lim_rel and np.abs(dF).max() * EV_TO_MEV < lim_f         and dV.max() / Vmax < lim_v
    print("    VERDICT             %s" % ("PASS" if ok else "FAIL -- do not read the times"))
    if verify_only:
        # --verify-only: correctness and nothing else.  Useful when someone else owns the
        # card and a timing number would be a lie.
        return 0 if ok else 1

    # --- timing, ABAB, one process ---------------------------------------------
    # Three rounds, and the minimum of each engine is reported: on a shared card
    # interference only ever adds time, so the minimum is the closest thing to the
    # engine's own cost.  A single pass per engine would also sit the first one's
    # page-in and autotune next to the second one's steady state.
    def step_a():
        a.run_dev(pa, box, want_forces=False)

    def step_b():
        b.run_dev(pb, box, want_forces=False)

    ra, rb = [], []
    for r in range(3):
        ra.append(host_time(step_a, iters))
        rb.append(host_time(step_b, iters))
        print("    round %d   fp64 %8.4f ms   fp32 %8.4f ms   speedup %.3f x"
              % (r + 1, ra[-1], rb[-1], ra[-1] / rb[-1]))
    ma, mb = min(ra), min(rb)

    print()
    print("=== %s ===" % ("RESULT" if ok else "RESULT (unverified: correctness failed)"))
    print("    fp64 engine    %8.4f ms/step   %8.2f ns/day" % (ma, 86.4 / ma))
    print("    fp32 engine    %8.4f ms/step   %8.2f ns/day" % (mb, 86.4 / mb))
    print("    fp32 gain      %8.3f x  over this engine's own fp64 build" % (ma / mb))
    print()
    print("    Same card, same box, from the earlier round:")
    print("      stock DeePMD, fp64                    %6.2f ms   (baseline)" % REF_STOCK_FP64)
    print("      this engine, fp64                     %6.2f ms   (%.2fx)"
          % (REF_OURS_FP64, REF_STOCK_FP64 / REF_OURS_FP64))
    print("      stock DeePMD, mixed-precision graph   %6.2f ms   (%.2fx)"
          % (REF_STOCK_MIXED, REF_STOCK_FP64 / REF_STOCK_MIXED))
    print("      -> if the two axes compose, this run should land near %.2f ms;" % 2.44)
    print("         if fp32 is the same axis, near %.2f ms." % REF_STOCK_MIXED)
    print("      measured fp64/fp32 = %.2f ms / %.2f ms" % (ma, mb))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
