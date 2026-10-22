#!/usr/bin/env python
"""G0: per-graph TensorFlow reference -- E/F/V, intermediates, and steady-state timing.

Runs each frozen GraphDef on the same water conformation (mix.pdb, 2592 atoms,
O/H type map) with the S1 feed recipe, dumps every interesting intermediate by
name into results/g0/reference_<tag>.npz, and measures ms/call with a long
warm-up (short windows read ~23% high on this GPU -- see S5 benchmark notes).

Read-only w.r.t. the .pb files.

Usage:
  LD_LIBRARY_PATH=$ENV/lib CUDA_VISIBLE_DEVICES=2 $ENV/bin/python tools/g0_reference.py
"""
import json
import os
import re
import sys
import time

import numpy as np

# run as `python tools/g0_reference.py`: sys.path[0] is tools/, not the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import ROOT, MIX_PDB as PDB, GRAPHS as _P   # noqa: E402

OUTDIR = os.path.join(ROOT, "results", "g0")

GRAPHS = [
    ("v1_water_compress", _P["v1"]),
    ("new_residual_compress", _P["newC"]),
    ("new_residual_plain", _P["newP"]),
]

# Intermediate tensors worth capturing.  Matched as regexes against node names;
# every fetch is guarded, so a miss is recorded, never fatal.
PATTERNS = [
    r"^o_(energy|force|virial|atom_energy|atom_virial|descriptor)$",
    r"^o_rmat$", r"^o_rij$", r"^o_nlist$", r"^o_rmat_deriv$",
    r"^ProdEnvMatA$", r"^ProdEnvMatA:[123]$",
    r"^filter_type_\d+/(Slice|Slice_1|Slice_2|Reshape|Reshape_1|Reshape_2)$",
    r"^filter_type_\d+/TabulateFusion(SeA)?(_1)?$",
    r"^filter_type_\d+/add(_1)?$",
    r"^filter_type_\d+/mul(_1)?$",
    r"^filter_type_\d+/MatMul(_1)?$",
    r"^filter_type_\d+/Reshape_[456]$",
    r"^filter_type_\d+/truediv(_1)?$",
    r"^concat_3$", r"^concat_1$",
    r"^Reshape_2[3-9]$", r"^Reshape_3[01]$",
    r"^add_(9|1[0-3])$", r"^mul_[356]$", r"^mul_7$",
    r"^MatMul(_1)?$", r"^Sigmoid$", r"^transpose(_1)?$",
    r"^residual_mlp/fc_weight/read$", r"^residual_mlp/fc_bias/read$",
    r"^residual_mlp/fc_out_weight/read$", r"^residual_mlp/fc_out_bias/read$",
    r"^final_layer_type_\d+/(MatMul|BiasAdd)$",
    r"^layer_[012]_type_\d+/(MatMul|BiasAdd|Tanh|add)$",
    r"^Select$", r"^Select_1$", r"^GatherV2(_1)?$", r"^embedding_lookup(_1)?$",
]


def read_pdb(path):
    box, names, xyz = None, [], []
    for line in open(path):
        if line.startswith("CRYST1"):
            box = [float(line[6:15]), float(line[15:24]), float(line[24:33])]
        elif line.startswith(("ATOM", "HETATM")):
            names.append(line[76:78].strip())
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(xyz, np.float64), np.asarray(box, np.float64), names


def build_feed(g, coords_s, atypes_s, natoms, box3):
    return {
        g.get_tensor_by_name("t_coord:0"): coords_s.reshape(-1).astype(np.float64),
        g.get_tensor_by_name("t_box:0"): np.diag(box3).reshape(-1).astype(np.float64),
        g.get_tensor_by_name("t_type:0"): atypes_s.reshape(-1).astype(np.int32),
        g.get_tensor_by_name("t_natoms:0"): np.array(
            [natoms, natoms, int((atypes_s == 0).sum()), int((atypes_s == 1).sum())],
            np.int32),
        g.get_tensor_by_name("t_mesh:0"): np.zeros(6, np.int32),
    }


def run_one(tag, path, coords, box3, atypes):
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    import deepmd  # noqa: F401  registers the custom ops

    natoms = len(atypes)
    order = np.argsort(atypes, kind="stable")
    coords_s, atypes_s = coords[order], atypes[order]

    gd = tf.compat.v1.GraphDef()
    with open(path, "rb") as f:
        gd.ParseFromString(f.read())
    tf.compat.v1.reset_default_graph()
    tf.import_graph_def(gd, name="")
    g = tf.compat.v1.get_default_graph()
    feed = build_feed(g, coords_s, atypes_s, natoms, box3)

    names = sorted(set(n.name for n in gd.node))
    want = []
    for pat in PATTERNS:
        rx = re.compile(pat)
        want += [n for n in names if rx.match(n)]
    want = sorted(set(want))
    # drop :N suffixed pseudo entries that are not real nodes
    want = [w for w in want if w in set(n.name for n in gd.node)]

    rec = {"tag": tag, "path": path, "natoms": natoms, "n_wanted": len(want)}
    sess = tf.compat.v1.Session()
    out, failed = {}, []
    for nm in want:
        try:
            v = sess.run(g.get_tensor_by_name(nm + ":0"), feed_dict=feed)
            out[nm.replace("/", "__")] = v
        except Exception as e:
            failed.append([nm, str(e)[:300]])
    rec["n_ok"] = len(out)
    rec["n_failed"] = len(failed)
    rec["failed"] = failed

    # outputs, as scalars for the record
    E = float(np.asarray(out["o_energy"]).ravel()[0])
    F = np.asarray(out["o_force"]).reshape(natoms, 3)
    V = np.asarray(out["o_virial"]).reshape(3, 3)
    rec["E"] = E
    rec["F_absmax"] = float(np.abs(F).max())
    rec["sum_F_absmax"] = float(np.abs(F.sum(axis=0)).max())
    rec["V_trace"] = float(np.trace(V))
    rec["E_per_atom"] = E / natoms

    # steady-state timing: 20 warm-up + 3 x 50
    for _ in range(20):
        sess.run(g.get_tensor_by_name("o_energy:0"), feed_dict=feed)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(g.get_tensor_by_name("o_energy:0"), feed_dict=feed)
        ts.append((time.perf_counter() - t0) / 50 * 1e3)
    rec["ms_per_call"] = ts
    rec["ms_mean"] = float(np.mean(ts))

    # repeatability
    E2 = float(np.asarray(
        sess.run(g.get_tensor_by_name("o_energy:0"), feed_dict=feed)).ravel()[0])
    rec["repeat_dE"] = abs(E2 - E)
    sess.close()

    np.savez_compressed(
        os.path.join(OUTDIR, "reference_%s.npz" % tag),
        _coords=coords, _coords_sorted=coords_s, _box3=box3,
        _atypes=atypes, _atypes_sorted=atypes_s, _order=order, **out)
    return rec


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    coords, box3, names = read_pdb(PDB)
    atypes = np.asarray([["O", "H"].index(n) for n in names], np.int32)
    print("[input] natoms=%d O=%d H=%d box=%s"
          % (len(names), int((atypes == 0).sum()), int((atypes == 1).sum()), box3),
          flush=True)
    report = {}
    for tag, path in GRAPHS:
        print("=== %s" % tag, flush=True)
        try:
            r = run_one(tag, path, coords, box3, atypes)
        except Exception as e:
            import traceback
            traceback.print_exc()
            r = {"tag": tag, "path": path, "error": str(e)[:1000]}
        report[tag] = r
        print("   E=%.12f  |F|max=%.9f  Vtr=%.6f  ms=%.4f  ok=%s/%s"
              % (r.get("E", float("nan")), r.get("F_absmax", float("nan")),
                 r.get("V_trace", float("nan")), r.get("ms_mean", float("nan")),
                 r.get("n_ok"), r.get("n_wanted")), flush=True)
    with open(os.path.join(OUTDIR, "reference_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", os.path.join(OUTDIR, "reference_report.json"))


if __name__ == "__main__":
    sys.exit(main())
