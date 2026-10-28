#!/usr/bin/env python
"""Our engine against the original DeePMD, on identical configurations.

    python tools/accuracy_vs_stock.py <tag> [traj.npz]

A is the stock DeePMD (`DeepPot`, the graph as frozen), B is the DPCE chain -- CUDA
descriptor, fitting net from the AOTInductor package, i.e. the fastest engine we ship.
Both evaluate the *same* coordinates and box, so every number below is an engine
difference, not a model difference: the model file is identical on both sides.

Two configurations are reported, because they answer different questions:

  single conformation -- the equilibrated first frame.  One sample, so it is the
                         cleanest read on whether the arithmetic is right at all.
  trajectory          -- every frame of a 50 ps NPT run.  This is where a neighbour
                         list that drops a pair, or a descriptor that is only correct
                         at the reference geometry, shows up.

The metrics are the collaborator's five, plus the distributions behind them.  The
scale that matters is the model's own: DNN@MB-pol is ~45 meV/A away from the reference
it was fitted to, so an engine error three orders below that is not a physics result.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (GRAPHS, ROOT, atypes_from_names,         # noqa: E402
                     aoti_path, graph, package, resolve_structure, se_a_bin)
from ir.torch_backend import load_ir_package                   # noqa: E402
from ir.torch_chain import TorchChain, engine_dtype            # noqa: E402
from tools.perf_round import read_pdb                          # noqa: E402

EV_TO_MEV = 1000.0
DNN_MB_POL_RMSE_MEV = 45.0


def engine_order(coords, atypes):
    """Atoms grouped by type -- the order every real caller feeds the model."""
    o = np.argsort(atypes, kind="stable")
    return np.ascontiguousarray(coords[o], np.float64), np.ascontiguousarray(atypes[o])


def build_torch(tag, atypes, natoms, use_aoti=True):
    ir, T = load_ir_package(package(tag))
    g = ir["geometry"]
    # Which artifact to load follows from which engine is in the tree: an AOTI package
    # bakes its dtype in, so the fp32 descriptor needs the fp32 fitting net.  The dtype
    # comes from libdpce_se_a.so, not from a flag -- a run that loaded the fp64 artifact
    # against the fp32 descriptor would fail confusingly deep inside torch, and this is
    # the same discipline the C++ side uses.
    dt = engine_dtype()
    aoti = aoti_path(tag, dt)
    have_aoti = use_aoti and os.path.exists(aoti)
    # Without an AOTI package the chain would take its CUDA-graph branch, and capturing
    # the graph is not permitted on every model -- `model_with_residual_compress` dies
    # there with "operation not permitted when stream is capturing", which reads as an
    # engine failure and is not one.  The eager branch below it is the intended fallback
    # and needs no capture, so the graph is only worth having when there is an AOTI
    # package to replay, in which case this branch is not taken at all.
    chain = TorchChain(se_a_bin(tag),
                       os.path.join(package(tag), "tensors.bin"),
                       natoms, int(g["n_slots"]), int(g["n_channels"]),
                       int(g["axis_neuron"]), ir, T, atypes,
                       use_graph=have_aoti,
                       aoti_path=aoti if have_aoti else None)
    return chain, ("aoti" if have_aoti else "eager")


def evaluate_stock(path, frames, boxes, atypes, natoms):
    from deepmd.infer import DeepPot
    dp = DeepPot(path)
    out = []
    t0 = time.perf_counter()
    for c, b in zip(frames, boxes):
        e, f, v = dp.eval(c.reshape(1, natoms, 3), b.reshape(1, 9), atypes)
        out.append((float(np.asarray(e).ravel()[0]),
                    np.asarray(f).reshape(natoms, 3).copy(),
                    np.asarray(v).reshape(3, 3).copy()))
    return out, time.perf_counter() - t0


def evaluate_ours(chain, frames, boxes):
    out = []
    t0 = time.perf_counter()
    for c, b in zip(frames, boxes):
        e, _ae, F, V = chain.run_host(c, b.reshape(9))
        out.append((e, F, V))
    return out, time.perf_counter() - t0


def frame_metrics(a, b, natoms):
    """One frame's worth of differences.  a, b are (E, F(natoms,3), V(3,3))."""
    dE = (b[0] - a[0]) * EV_TO_MEV
    dF = (b[1] - a[1]) * EV_TO_MEV                       # (natoms, 3), meV/A
    dV = (b[2] - a[2]) * EV_TO_MEV                       # (3, 3), meV
    f1 = a[1].ravel()
    rms1 = float(np.sqrt(np.mean(f1 ** 2)))          # eV/A
    rmsd = float(np.sqrt(np.mean(dF.ravel() ** 2)))  # meV/A
    # `rel` has to be dimensionless, so the numerator is taken in the same unit as the
    # denominator.  Dividing the meV/A rms by the eV/A rms -- which is what this did --
    # reported every ratio 1000x too large: the fp64 reference's true 4.8e-14 printed as
    # 4.8e-11, and a correct fp32 engine's 2.7e-6 printed as 2.7e-3, which then tripped
    # this tool's own SUSPECT threshold.  `rms` above stays in meV/A, where a reader
    # wants it.
    rmsd_ev = float(np.sqrt(np.mean((b[1] - a[1]).ravel() ** 2)))
    num = float(np.sum(f1 * b[1].ravel()))
    den = float(np.linalg.norm(f1) * np.linalg.norm(b[1].ravel()))
    return {
        "dE": dE,
        "cmax": float(np.abs(dF).max()),                 # max component
        "nmax": float(np.linalg.norm(dF, axis=1).max()),  # max atom vector norm
        "rms": rmsd,
        "rms_ev": rmsd_ev,
        "rel": rmsd_ev / rms1 if rms1 > 0 else 0.0,
        "corr": num / den if den > 0 else 1.0,
        "dV": float(np.abs(dV).max()),
        "vtr": float(np.trace(b[2] - a[2]) * EV_TO_MEV),
        "f1max": float(np.abs(a[1]).max()),
        "f1rms": rms1,
        "Ea": a[0],
        "Eb": b[0],
    }


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "compress"
    traj = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "input", "traj.npz")
    if not os.path.exists(traj):
        print("missing trajectory: %s" % traj)
        return 2

    _c, _b, names = read_pdb(resolve_structure())
    natoms = len(names)
    _ir, _T = load_ir_package(package(tag))
    atypes = atypes_from_names(names, _ir["model"]["type_map"])

    d = np.load(traj)
    frames_all, boxes_all = d["coords"], d["boxes"]
    # DPCE_MAXFRAMES bounds the work: the stock side is what makes this slow, and at
    # high pressure (where the neighbour count is larger) it is far slower than the
    # 500-frame baseline run suggests.
    mf = int(os.environ.get("DPCE_MAXFRAMES", "0"))
    if mf > 0:
        frames_all, boxes_all = frames_all[:mf], boxes_all[:mf]
    frames = np.ascontiguousarray(frames_all[:, np.argsort(atypes, kind="stable")], np.float64)
    atypes_e = np.ascontiguousarray(atypes[np.argsort(atypes, kind="stable")], np.int32)

    print("=== %s   A=stock DeepPMD   B=DPCE (pytorch/aoti)" % tag)
    print("    graph A/B : %s" % graph(tag))
    print("    frames    : %d x %d atoms" % (len(frames), natoms))

    # DPCE_NO_AOTI=1 falls back to the eager torch graph.  The two are supposed to be
    # the same arithmetic; when they are not, this is what tells the two paths apart.
    chain, eng = build_torch(tag, atypes_e, natoms,
                             use_aoti=os.environ.get("DPCE_NO_AOTI") != "1")
    print("    engine B  : %s  (%d nodes in the energy DAG)"
          % (eng, len(chain.model.ir["dag"]["nodes"]) if hasattr(chain.model, "ir") else -1))
    print("    dtype B   : float%d  (read from libdpce_se_a.so)" % (chain.fp_bytes * 8))
    print("    artifact  : %s" % (getattr(chain, "aoti_path", "-")))

    t0 = time.perf_counter()
    ref, t_stock = evaluate_stock(graph(tag), frames, boxes_all, atypes_e, natoms)
    ours, t_ours = evaluate_ours(chain, frames, boxes_all)
    print("    eval      : stock %.2f s   ours %.2f s" % (t_stock, t_ours))

    per = [frame_metrics(a, b, natoms) for a, b in zip(ref, ours)]
    good = [i for i, p in enumerate(per) if np.isfinite(p["dE"])]
    if len(good) != len(per):
        print("    WARNING   : %d non-finite frames excluded" % (len(per) - len(good)))
    per = [per[i] for i in good]

    one = per[:1]        # frame 0 is the equilibrated single conformation
    print()
    print("--- [1] the five metrics ---")
    print("    %-30s %18s %18s" % ("", "single conformation", "trajectory %d frames" % len(per)))
    print("    %-30s %18.4f %18.4f   meV" % ("Max |dEnergy|",
                                             abs(one[0]["dE"]), max(abs(r["dE"]) for r in per)))
    print("    %-30s %18.4f %18.4f   meV/A" % ("Max |dForce| (component)",
                                               one[0]["cmax"], max(r["cmax"] for r in per)))
    print("    %-30s %18.4f %18.4f   meV/A" % ("Max |dForce| (vector norm)",
                                               one[0]["nmax"], max(r["nmax"] for r in per)))
    print("    %-30s %18.4f %18.4f   meV" % ("Max |dVirial| (component)",
                                             one[0]["dV"], max(r["dV"] for r in per)))
    print("    %-30s %18.6e %18.6e" % ("Max relative rms(dF)/rms(F)",
                                       one[0]["rel"], max(r["rel"] for r in per)))
    print("    %-30s %18.9f %18.9f" % ("Min correlation (F1 vs F2)",
                                       one[0]["corr"], min(r["corr"] for r in per)))

    print()
    print("--- [2] raw numbers on the single conformation ---")
    print("    E   A %+.9f eV   B %+.9f eV   A-B %+.9e eV"
          % (one[0]["Ea"], one[0]["Eb"], one[0]["Ea"] - one[0]["Eb"]))
    print("    |F|max  A %.9f  B %.9f eV/A" % (one[0]["f1max"],
                                               one[0]["f1max"] + one[0]["cmax"] / EV_TO_MEV))
    print("    rms(F)  A %.9f eV/A" % one[0]["f1rms"])

    print()
    print("--- [3] per-frame distribution over the trajectory (meV/A unless noted) ---")
    for key, label in (("cmax", "max|dF| (component)"), ("nmax", "max|dF| (atom norm)"),
                       ("rms", "rms|dF| (components)"), ("rel", "rms(dF)/rms(F1)"),
                       ("dE", "|dE| (meV)"), ("dV", "max|dV| (meV)")):
        v = np.array([r[key] for r in per])
        fmt = "%10.3e" if key == "rel" else "%10.4f"
        print(("    %-24s mean " + fmt + "  median " + fmt + "  p95 " + fmt
               + "  max " + fmt)
              % (label, v.mean(), np.median(v), np.percentile(v, 95), v.max()))

    print()
    print("--- [4] is dE a constant offset or a varying force-field difference? ---")
    dE = np.array([r["dE"] for r in per])
    print("    signed dE (B-A)  mean %+.4f  std %.4f  min %+.4f  max %+.4f meV"
          % (dE.mean(), dE.std(), dE.min(), dE.max()))

    print()
    print("--- [5] virial / pressure scale ---")
    vol = float(np.prod(np.diagonal(boxes_all[0])))
    vtr = np.array([r["vtr"] for r in per])
    print("    volume (frame 0)            : %.3f A^3" % vol)
    # 1 meV/A^3 = 1.602176634e-22 J / 1e-30 m^3 = 1.602176634e8 Pa = 1602.176634 bar.
    # This factor was 1.602176634e-2, i.e. five orders too small, so the implied
    # pressure error was understated by 1e5.
    dP = np.abs(vtr).max() / (3.0 * vol) * 1.602176634e3
    print("    |dV| max comp  max %.4e meV -> implied |dP| ~ %.4e bar"
          % (np.abs(vtr).max(), dP))

    print()
    print("--- [6] reference scales ---")
    print("    DNN@MB-pol force RMSE vs MB-pol : ~%.0f meV/A" % DNN_MB_POL_RMSE_MEV)
    print("    ratio max|dF|(atom norm) / %.0f : %.6f  (%.4f %%)"
          % (DNN_MB_POL_RMSE_MEV, max(r["nmax"] for r in per) / DNN_MB_POL_RMSE_MEV,
             max(r["nmax"] for r in per) / DNN_MB_POL_RMSE_MEV * 100))

    # A rounding-level comparison has rel ~1e-10 for an fp64 engine and ~1e-7 for an
    # fp32 one.  Anything orders of magnitude above *its own* working precision is not a
    # result, it is a broken run -- and a broken run that prints a number is worse than
    # one that fails, because the number gets believed.  This has happened: a loaded GPU
    # once produced rel = 1000 exactly (one side returning zero forces).
    #
    # The threshold follows the engine's dtype rather than being loosened by hand.  Both
    # the number and the threshold it was judged against are printed, so a reader can see
    # which one moved; the fp32 door is not a way to hide a regression.
    worst_rel = max(r["rel"] for r in per)
    worst_f = max(r["nmax"] for r in per)
    # The limits are the engine's own working precision, and the force limit is stated
    # against the model's error rather than as a bare constant: 45 meV/A is what the
    # potential is worth, so anything a thousand times below that is not physics and a
    # broken run cannot hide under it.  Both the number and the limit are printed so a
    # reader can see which one moved -- this is a widened door for fp32, not a hidden one.
    # In corrected (dimensionless) units.  The fp64 pair is the same strictness the
    # tool always had -- 1e-6 in the old, 1000x-inflated units is 1e-9 here -- so this
    # does not loosen the fp64 gate, it only makes the number it gates on mean something.
    # The fp32 pair is the fp32 engine's own working precision: 1e-5 relative, and a
    # force limit a thousand times below the model's 45 meV/A.
    lim_rel, lim_f = ((1e-5, DNN_MB_POL_RMSE_MEV / 1000.0) if chain.fp_bytes == 4
                      else (1e-9, 1e-3))
    print()
    print("--- [7] this run's own acceptance limit ---")
    print("    engine dtype        : float%d" % (chain.fp_bytes * 8))
    print("    max rel %.3e   vs limit %.0e" % (worst_rel, lim_rel))
    print("    max|dF| %.3e meV/A   vs limit %.0e" % (worst_f, lim_f))
    if worst_rel > lim_rel or worst_f > lim_f:
        print()
        print("  " + "!" * 66)
        print("  !! SUSPECT: max rel %.3e (limit %.0e for this dtype), max|dF| %.3e meV/A"
              % (worst_rel, lim_rel, worst_f))
        print("  !! This is not an engine difference, it is a broken run.")
        print("  !! Repeat it -- and if it repeats, check whether the GPU is loaded.")
        print("  " + "!" * 66)

    out = os.path.join(ROOT, "results", "accuracy_%s.json" % tag)
    # A bare relative filename has no directory to make, and os.makedirs('')
    # raises.  See ir.paths.write_atomic.
    _d = os.path.dirname(out)
    if _d:
        os.makedirs(_d, exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"tag": tag, "graph": graph(tag), "engine": eng, "natoms": natoms,
                   "frames": len(per), "traj": traj,
                   "single": per[0], "per_frame": per,
                   "ms_per_call_stock": t_stock / len(per) * 1e3,
                   "ms_per_call_ours": t_ours / len(per) * 1e3}, fh, indent=1)
    print()
    print("WROTE %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
