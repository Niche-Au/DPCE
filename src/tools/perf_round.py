#!/usr/bin/env python
"""Per-round performance measurement.

  python tools/perf_round.py tf   <tag>
  python tools/perf_round.py dpce <tag>

Both sides run the SAME scope -- coordinates in, E/F/V out, neighbour list included --
under the SAME long-warm-up protocol (200 warm-up + 3 x 200), in separate processes,
so the two can be interleaved ABAB.

`tf`   : DeepPot, the frozen graph's own path (the baseline each model must be judged
         against; 指导_v3 §7.3 forbids reusing another model's ratio).
`dpce` : the G4 chain on the GPU -- neighbour list -> R -> A -> D -> energy DAG
         forward -> energy DAG backward -> T -> q -> F/V.

Reported per process: ms/call, ns/day at dt=1 fs, and peak VRAM attributed to our own
PID (the node is shared, so whole-card numbers would include other people's work).
"""
import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import (ROOT, V14, GRAPHS, NLIST_LIB, MIX_PDB,  # noqa: E402
                      GENERIC_LIB_DIR, PERF_DIR, package, tensors)
WARM, ROUNDS, PER_ROUND = 200, 3, 200


def read_pdb(path):
    box, names, xyz = None, [], []
    for line in open(path):
        if line.startswith("CRYST1"):
            box = [float(line[6:15]), float(line[15:24]), float(line[24:33])]
        elif line.startswith(("ATOM", "HETATM")):
            names.append(line[76:78].strip())
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(xyz, np.float64), np.asarray(box, np.float64), names


def own_peak_mib(pid):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader"], text=True)
    except Exception:
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            return int(parts[1].split()[0])
    return None


def run_tf(tag, coords, box9, atypes, natoms, box3):
    import tensorflow as tf
    import deepmd
    from deepmd.infer import DeepPot
    dp = DeepPot(GRAPHS[tag])
    dp.eval(coords.reshape(1, natoms, 3), box9, atypes)
    for _ in range(WARM):
        e, f, v = dp.eval(coords.reshape(1, natoms, 3), box9, atypes)
    means = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(PER_ROUND):
            e, f, v = dp.eval(coords.reshape(1, natoms, 3), box9, atypes)
        means.append((time.perf_counter() - t0) / PER_ROUND * 1e3)
    return means, float(np.asarray(e).ravel()[0]), \
        float(np.abs(np.asarray(f).reshape(natoms, 3)).max())


def run_dpce_host(tag, coords, box9, atypes, natoms, box3):
    """The host-orchestrated chain, kept as the ablation baseline.

    Four stages, each bracketed by a device<->host round trip: ~218 MB of PCIe traffic
    per call.  Correct, and the thing the device-resident chain replaces.
    """
    from ir.schema import load_package
    from ir.planner import Planner
    from ir.planbin import PlanWriter
    from ir import seabin

    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    pl = Planner(ir, atypes.astype(np.int64))
    pl.ir = ir
    pl.build()
    out = os.path.join(ROOT, "results", "perf")
    os.makedirs(out, exist_ok=True)
    plan = os.path.join(out, "plan_%s.bin" % tag)
    sea = os.path.join(out, "se_a_%s.bin" % tag)
    PlanWriter(pl, T, ir["tensors"]).write(plan)
    seabin.write(ir, sea)

    g = ir["geometry"]
    nsl = int(g["n_slots"])
    ndim = int(g["n_dim"])
    M = int(g["n_channels"])
    ax = int(g["axis_neuron"])
    rcut, smth, ntypes, sel = seabin.nlist_params(ir)

    nl = ctypes.CDLL(NLIST_LIB)
    nl.dpce_nlist_build.restype = ctypes.c_int
    # h_pos, h_box, h_types, nloc, rcut, h_sel, ntypes, n_slots,
    # h_nl, h_rij, h_ncand, h_overflow, stream  -- 13 parameters
    nl.dpce_nlist_build.argtypes = ([ctypes.c_void_p] * 3
                                    + [ctypes.c_int, ctypes.c_double,
                                       ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                                    + [ctypes.c_void_p] * 5)

    sa = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_se_a.so"))
    sa.dpce_se_a_create.restype = ctypes.c_void_p
    sa.dpce_se_a_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    sa.dpce_se_a_forward_host.restype = ctypes.c_int
    sa.dpce_se_a_forward_host.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    sa.dpce_se_a_backward_host.restype = ctypes.c_int
    sa.dpce_se_a_backward_host.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 6

    ge = ctypes.CDLL(os.path.join(ROOT, "src", "generic", "libdpce_generic.so"))
    ge.dpce_generic_create.restype = ctypes.c_void_p
    ge.dpce_generic_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    ge.dpce_generic_eval_host.restype = ctypes.c_int
    # h, desc, atype, n_desc, energy, atom_energy, dE_ddesc  -- 7 parameters
    ge.dpce_generic_eval_host.argtypes = ([ctypes.c_void_p]
                                          + [ctypes.c_void_p] * 2
                                          + [ctypes.c_long]
                                          + [ctypes.c_void_p] * 3)

    hsea = sa.dpce_se_a_create(sea.encode(), os.path.join(pkg, "tensors.bin").encode(),
                               natoms)
    hgen = ge.dpce_generic_create(plan.encode(),
                                  os.path.join(pkg, "tensors.bin").encode())
    if not hsea or not hgen:
        raise RuntimeError("create failed")

    pos = np.ascontiguousarray(coords)
    box = np.ascontiguousarray(box9.reshape(3, 3))
    typ = np.ascontiguousarray(atypes.astype(np.int32))
    selc = np.ascontiguousarray(np.asarray(sel, dtype=np.int32))
    h_nl = np.zeros(natoms * nsl, dtype=np.int32)
    h_rij = np.zeros(natoms * nsl * 3, dtype=np.float64)
    h_ncand = np.zeros(natoms, dtype=np.int32)
    h_ovf = np.zeros(1, dtype=np.int32)
    D = np.zeros(natoms * M * ax, dtype=np.float64)
    e_out = np.zeros(1, dtype=np.float64)
    ae = np.zeros(natoms, dtype=np.float64)
    dd = np.zeros(natoms * M * ax, dtype=np.float64)
    F = np.zeros(natoms * 3, dtype=np.float64)
    V = np.zeros(9, dtype=np.float64)

    def once():
        rc = nl.dpce_nlist_build(
            ctypes.c_void_p(pos.ctypes.data), ctypes.c_void_p(box.ctypes.data),
            ctypes.c_void_p(typ.ctypes.data), natoms, rcut,
            ctypes.c_void_p(selc.ctypes.data), ntypes, nsl,
            ctypes.c_void_p(h_nl.ctypes.data), ctypes.c_void_p(h_rij.ctypes.data),
            ctypes.c_void_p(h_ncand.ctypes.data), ctypes.c_void_p(h_ovf.ctypes.data),
            ctypes.c_void_p(0))
        if rc != 0:
            raise RuntimeError("nlist rc=%d" % rc)
        if sa.dpce_se_a_forward_host(
                ctypes.c_void_p(hsea), ctypes.c_void_p(h_nl.ctypes.data),
                ctypes.c_void_p(h_rij.ctypes.data), ctypes.c_void_p(typ.ctypes.data),
                ctypes.c_void_p(D.ctypes.data)) != 0:
            raise RuntimeError("se_a forward: %s" % sa.dpce_se_a_error().decode())
        if ge.dpce_generic_eval_host(
                ctypes.c_void_p(hgen), ctypes.c_void_p(D.ctypes.data),
                ctypes.c_void_p(typ.ctypes.data), ctypes.c_long(D.size),
                ctypes.c_void_p(e_out.ctypes.data), ctypes.c_void_p(ae.ctypes.data),
                ctypes.c_void_p(dd.ctypes.data)) != 0:
            raise RuntimeError("generic eval: %s" % ge.dpce_generic_error().decode())
        if sa.dpce_se_a_backward_host(
                ctypes.c_void_p(hsea), ctypes.c_void_p(h_nl.ctypes.data),
                ctypes.c_void_p(h_rij.ctypes.data), ctypes.c_void_p(typ.ctypes.data),
                ctypes.c_void_p(dd.ctypes.data), ctypes.c_void_p(F.ctypes.data),
                ctypes.c_void_p(V.ctypes.data)) != 0:
            raise RuntimeError("se_a backward: %s" % sa.dpce_se_a_error().decode())

    once()
    for _ in range(WARM):
        once()
    means = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(PER_ROUND):
            once()
        means.append((time.perf_counter() - t0) / PER_ROUND * 1e3)
    return means, float(e_out[0]), float(np.abs(F.reshape(natoms, 3)).max())


def engine_order(coords, atypes):
    """Reorder atoms the way the model wants them: grouped by type.

    The frozen graph slices its inputs on per-type counts, so every real caller feeds
    type-grouped atoms -- the OpenMM adapter does the reordering on the device.  Running
    the benchmarks in PDB order instead (O,H,H,O,...) misrepresents the real path twice:
    each type block becomes a strided gather rather than a contiguous one, and the
    fitting net sees a different row layout.  All the tools use this so their numbers
    mean what MD means.
    """
    order = np.argsort(atypes, kind="stable")
    return (np.ascontiguousarray(coords[order], np.float64),
            np.ascontiguousarray(atypes[order], np.int32))


def build_chain(tag, atypes, natoms, fuse=True):
    """IR package -> plan + parameter block -> an open device-resident chain.

    Returns (chain, build_ms).  The build is the "compile and plan" step the guide
    asks to report separately: it runs once per model, not once per step.
    """
    from ir.schema import load_package
    from ir.planner import Planner
    from ir.planbin import PlanWriter
    from ir import seabin
    from ir.chain import DeviceChain

    t0 = time.perf_counter()
    pkg = package(tag)
    ir, T, _ = load_package(pkg)
    pl = Planner(ir, atypes.astype(np.int64), fuse=fuse)
    pl.ir = ir
    pl.build()
    out = os.path.join(ROOT, "results", "perf")
    os.makedirs(out, exist_ok=True)
    suffix = "" if fuse else "_nofuse"
    plan = os.path.join(out, "plan_%s%s.bin" % (tag, suffix))
    sea = os.path.join(out, "se_a_%s%s.bin" % (tag, suffix))
    PlanWriter(pl, T, ir["tensors"]).write(plan)
    counts = [int((atypes == t).sum()) for t in range(int(ir["geometry"]["type_count"]))]
    seabin.write(ir, sea, counts, natoms)
    g = ir["geometry"]
    chain = DeviceChain(sea, plan, os.path.join(pkg, "tensors.bin"), natoms,
                        int(g["n_slots"]), int(g["n_channels"]), int(g["axis_neuron"]),
                        os.path.join(ROOT, "src", "generic"), atypes)
    return chain, (time.perf_counter() - t0) * 1e3


def run_dpce(tag, coords, box9, atypes, natoms, box3):
    """The production path: the device-resident chain.

    Neighbour list, descriptor, energy DAG and both backward passes run back to back on
    the GPU; only the coordinates go up (72 kB) and E/ae/F/V come back.  The
    host-orchestrated chain this replaces moved ~218 MB per call.
    """
    chain, build_ms = build_chain(tag, atypes, natoms)
    chain.run(coords, box9, atypes)          # first call: page in the tables
    for _ in range(WARM):
        chain.run(coords, box9, atypes)
    means = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(PER_ROUND):
            chain.run(coords, box9, atypes)
        means.append((time.perf_counter() - t0) / PER_ROUND * 1e3)
    e, ae, F, V = chain.run(coords, box9, atypes)
    return means, e, float(np.abs(F).max()), build_ms


def run_dpce_dev(tag, coords, box9, atypes, natoms, box3):
    """The OpenMM adapter's path: coordinates in on the device, forces out on the
    device.  The only PCIe traffic left is the scalar energy -- the same budget the
    v1.4 adapter works to."""
    chain, build_ms = build_chain(tag, atypes, natoms)
    dpos = chain.to_device(np.ascontiguousarray(coords, np.float64))
    chain.run_dev(dpos, box9, atypes)
    for _ in range(WARM):
        chain.run_dev(dpos, box9, atypes, want_forces=False)
    means = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(PER_ROUND):
            chain.run_dev(dpos, box9, atypes, want_forces=False)
        means.append((time.perf_counter() - t0) / PER_ROUND * 1e3)
    e, _ae, F, V = chain.run_dev(dpos, box9, atypes)
    return means, e, float(np.abs(F).max()), build_ms


def main():
    mode = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else "compress-residual"
    coords, box3, names = read_pdb(os.path.join(V14, "input", "mix.pdb"))
    natoms = len(names)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    coords, atypes = engine_order(coords, atypes)
    box9 = np.diag(box3).reshape(1, 9)
    pid = os.getpid()
    build_ms = None
    if mode == "tf":
        means, e, fmax = run_tf(tag, coords, box9, atypes, natoms, box3)
    elif mode == "dpce":
        means, e, fmax, build_ms = run_dpce(tag, coords, box9, atypes, natoms, box3)
    elif mode == "dpce-host":
        means, e, fmax = run_dpce_host(tag, coords, box9, atypes, natoms, box3)
    elif mode == "dpce-dev":
        means, e, fmax, build_ms = run_dpce_dev(tag, coords, box9, atypes, natoms, box3)
    else:
        raise SystemExit("mode must be tf | dpce | dpce-host | dpce-dev")
    rec = {"mode": mode, "tag": tag, "host": os.uname().nodename, "pid": pid,
           "natoms": natoms, "warmup": WARM, "rounds": ROUNDS,
           "per_round_ms": means, "mean_ms": float(np.mean(means)),
           "spread_pct": float((max(means) - min(means)) / np.mean(means) * 100),
           "ns_per_day_1fs": 86.4 / float(np.mean(means)),
           "energy_eV": e, "force_absmax": fmax, "build_ms": build_ms,
           "own_peak_MiB": own_peak_mib(pid)}
    print(json.dumps(rec))
    os.makedirs(os.path.join(ROOT, "results", "perf"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "perf", "perf.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
