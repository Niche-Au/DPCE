#!/usr/bin/env python
"""G1: verify an IR package against its frozen graph's own reference run.

Three independent checks per graph:

  1. SeAContract forward  (R -> descriptor)  vs the graph's `o_descriptor`
  2. IR energy DAG        (descriptor -> E)  vs the graph's `o_atom_energy` / `o_energy`
  3. IR VJP               (dE/ddescriptor)   vs `tf.gradients(o_energy, o_descriptor)`
     -- TensorFlow's own autodiff of the frozen graph, i.e. an oracle that shares no
     code with the IR
  4. full chain           (dE/dR -> F, V)    vs the graph's `o_force` / `o_virial`
  5. finite differences on the IR forward itself, as a fourth check on the VJP

Usage:  python tools/g1_verify.py <tag>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.schema import load_package            # noqa: E402
from ir.interp import Interp                  # noqa: E402
from ir.se_a import SeAContract               # noqa: E402
from ir import geometry                       # noqa: E402

from ir.paths import ROOT, GRAPHS          # noqa: E402, package
REF_TAG = {"v1": "v1_water_compress", "newC": "new_residual_compress",
           "newP": "new_residual_plain"}

RESULTS = []


def check(name, got, ref, tol_rel=1e-10):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = np.abs(got - ref)
    scale = max(np.abs(ref).max(), 1e-30)
    rel = d.max() / scale
    ok = rel < tol_rel
    RESULTS.append((name, ok, d.max(), rel, scale))
    print("  %-34s max|d|=%.3e  rel=%.3e  scale=%.3e  %s"
          % (name, d.max(), rel, scale, "OK" if ok else "**FAIL**"))
    return ok


def tf_dE_ddescriptor(graph_path, feed, natoms, nloc):
    import tensorflow as tf
    import deepmd  # noqa: F401
    tf.compat.v1.disable_eager_execution()
    gd = tf.compat.v1.GraphDef()
    with open(graph_path, "rb") as f:
        gd.ParseFromString(f.read())
    tf.compat.v1.reset_default_graph()
    tf.import_graph_def(gd, name="")
    g = tf.compat.v1.get_default_graph()
    e = g.get_tensor_by_name("o_energy:0")
    d = g.get_tensor_by_name("o_descriptor:0")
    grad = tf.gradients(tf.reduce_sum(e), d)[0]
    sess = tf.compat.v1.Session()
    out = sess.run(grad, feed_dict=feed)
    sess.close()
    return np.asarray(out).reshape(nloc, -1)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    pkg = package(tag)
    ir, T, smap = load_package(pkg)
    d = np.load(os.path.join(ROOT, "results", "g0",
                             "reference_%s.npz" % REF_TAG[tag]), allow_pickle=True)

    n_slots = int(ir["geometry"]["n_slots"])
    n_dim = int(ir["geometry"]["n_dim"])
    nloc = d["o_rmat"].shape[0]
    atype = d["_atypes_sorted"].astype(np.int64)
    R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(nloc, n_slots, n_dim)
    Dref = np.asarray(d["o_descriptor"], dtype=np.float64).reshape(nloc, -1)

    print("=== %s  (IR: %s, %d nodes)"
          % (tag, ir["schema_version"], len(ir["dag"]["nodes"])))

    # ---- 1. descriptor -----------------------------------------------------
    sac = SeAContract(ir, T)
    D = sac.forward(R, atype)
    check("1 SeAContract forward -> D", D, Dref)

    # ---- 2. energy ---------------------------------------------------------
    it = Interp(ir, T)
    res = it.eval(D, atype)
    ae_ref = np.asarray(d["o_atom_energy"], dtype=np.float64).reshape(-1)
    e_ref = float(np.asarray(d["o_energy"]).ravel()[0])
    check("2 atom energy", res["atom_energy"], ae_ref)
    check("2 total energy", [res["energy"]], [e_ref])

    # ---- 3. VJP vs TensorFlow autodiff ------------------------------------
    coords = np.asarray(d["_coords_sorted"], dtype=np.float64)
    box3 = np.asarray(d["_box3"], dtype=np.float64)
    n_t = int((atype == 0).sum())
    feed = {
        "t_coord:0": coords.reshape(-1),
        "t_box:0": np.diag(box3).reshape(-1),
        "t_type:0": atype.astype(np.int32),
        "t_natoms:0": np.array([nloc, nloc, n_t, nloc - n_t], np.int32),
        "t_mesh:0": np.zeros(6, np.int32),
    }
    import tensorflow as tf
    import deepmd  # noqa: F401
    tf.compat.v1.disable_eager_execution()
    gd = tf.compat.v1.GraphDef()
    with open(GRAPHS[tag], "rb") as f:
        gd.ParseFromString(f.read())
    tf.compat.v1.reset_default_graph()
    tf.import_graph_def(gd, name="")
    gg = tf.compat.v1.get_default_graph()
    feed_t = {gg.get_tensor_by_name(k): v for k, v in feed.items()}
    grad_node = tf.gradients(
        tf.reduce_sum(gg.get_tensor_by_name("o_energy:0")),
        gg.get_tensor_by_name("o_descriptor:0"))[0]
    sess = tf.compat.v1.Session()
    dD_ref = sess.run(grad_node, feed_dict=feed_t).reshape(nloc, -1)
    sess.close()
    check("3 VJP dE/ddescriptor vs TF", res["dE_ddescriptor"], dD_ref)

    # ---- 4. full chain to F/V ---------------------------------------------
    dR = sac.vjp(res["dE_ddescriptor"], R, atype)
    std = np.asarray(T[ir["geometry"]["normalization"]["std_tensor"]])
    F, V = geometry.force_virial(
        dR, np.asarray(d["o_rij"]).reshape(nloc, -1),
        np.asarray(d["o_nlist"]).reshape(nloc, -1), std, n_slots, n_dim,
        float(ir["geometry"]["cutoff"]), float(ir["geometry"]["cutoff_smoothing"]),
        atype)
    check("4 force", F, np.asarray(d["o_force"]).reshape(nloc, 3))
    check("4 virial", V, np.asarray(d["o_virial"]).reshape(3, 3))

    # ---- 5. finite differences on the IR forward ---------------------------
    rng = np.random.RandomState(0)
    eps = 1e-6
    for lbl, make in (("R", None),):
        e0 = it.eval(D, atype)["energy"]
        j = rng.randint(0, nloc)
        k = rng.randint(0, D.shape[1])
        Dp = D.copy()
        Dp[j, k] += eps
        Dm = D.copy()
        Dm[j, k] -= eps
        fd = (it.eval(Dp, atype)["energy"] - it.eval(Dm, atype)["energy"]) / (2 * eps)
        an = res["dE_ddescriptor"][j, k]
        RESULTS.append(("5 FD dE/dD[%d,%d]" % (j, k), abs(fd - an) < 1e-6 * max(1, abs(an)),
                        abs(fd - an), abs(fd - an) / max(abs(an), 1e-30), abs(an)))
        print("  %-34s fd=%.9f an=%.9f |d|=%.3e" %
              ("5 FD dE/dD[%d,%d]" % (j, k), fd, an, abs(fd - an)))

    # descriptor-level FD: perturb R through the table path
    j2 = rng.randint(0, nloc)
    s2 = rng.randint(0, n_slots)
    c2 = rng.randint(0, n_dim)
    Rp, Rm = R.copy(), R.copy()
    Rp[j2, s2, c2] += eps
    Rm[j2, s2, c2] -= eps
    e0 = it.eval(sac.forward(Rp, atype), atype)["energy"]
    e1 = it.eval(sac.forward(Rm, atype), atype)["energy"]
    fd = (e0 - e1) / (2 * eps)
    an = dR[j2, s2, c2]
    print("  %-34s fd=%.9f an=%.9f |d|=%.3e"
          % ("5 FD dE/dR[%d,%d,%d]" % (j2, s2, c2), fd, an, abs(fd - an)))
    RESULTS.append(("5 FD dE/dR", abs(fd - an) < 1e-4 * max(1, abs(an)),
                    abs(fd - an), 0.0, abs(an)))

    nfail = sum(1 for r in RESULTS if not r[1])
    print("  => %d checks, %d failed" % (len(RESULTS), nfail))
    with open(os.path.join(ROOT, "results", "g1", "verify_%s.json" % tag), "w") as f:
        json.dump([{"name": r[0], "ok": bool(r[1]), "max_abs": float(r[2]),
                    "rel": float(r[3]), "scale": float(r[4])} for r in RESULTS],
                  f, indent=1)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
