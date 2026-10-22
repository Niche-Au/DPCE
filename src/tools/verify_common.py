#!/usr/bin/env python
"""Shared verification of an IR v2 package against its frozen graph's reference run.

Used by `g1_verify.py` (IR built from the GraphDef) and `g2_verify.py` (IR built
from the v1 `model.cbin`).  The checks are the same in both cases, which is the
point: the two importers must land on the same numbers.
"""
import os

import numpy as np

from ir.schema import load_package
from ir.interp import Interp
from ir.se_a import SeAContract
from ir import geometry

RESULTS = []


def _check(name, got, ref, tol_rel=1e-10, quiet=False):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = np.abs(got - ref)
    scale = max(np.abs(ref).max(), 1e-30)
    rel = d.max() / scale
    ok = rel < tol_rel
    RESULTS.append((name, ok, float(d.max()), float(rel), float(scale)))
    if not quiet:
        print("  %-34s max|d|=%.3e  rel=%.3e  scale=%.3e  %s"
              % (name, d.max(), rel, scale, "OK" if ok else "**FAIL**"))
    return ok


def verify(pkg_dir, graph_path, ref_npz, label="", tf_grad=True, quiet=False):
    del RESULTS[:]
    ir, T, _ = load_package(pkg_dir)
    d = np.load(ref_npz, allow_pickle=True)

    n_slots = int(ir["geometry"]["n_slots"])
    n_dim = int(ir["geometry"]["n_dim"])
    nloc = d["o_rmat"].shape[0]
    atype = d["_atypes_sorted"].astype(np.int64)
    R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(nloc, n_slots, n_dim)
    Dref = np.asarray(d["o_descriptor"], dtype=np.float64).reshape(nloc, -1)

    if not quiet:
        print("=== %s  (%s, %d nodes, embedding=%s)"
              % (label, ir["schema_version"], len(ir["dag"]["nodes"]),
                 ir["embedding"]["kind"]))

    sac = SeAContract(ir, T)
    D = sac.forward(R, atype)
    _check("1 SeAContract forward -> D", D, Dref, quiet=quiet)

    it = Interp(ir, T)
    res = it.eval(D, atype)
    _check("2 atom energy", res["atom_energy"],
           np.asarray(d["o_atom_energy"]).reshape(-1), quiet=quiet)
    _check("2 total energy", [res["energy"]],
           [float(np.asarray(d["o_energy"]).ravel()[0])], quiet=quiet)

    if tf_grad:
        import tensorflow.compat.v1 as tf
        import deepmd                                    # noqa: F401
        tf.compat.v1.disable_eager_execution()
        gd = tf.compat.v1.GraphDef()
        with open(graph_path, "rb") as f:
            gd.ParseFromString(f.read())
        tf.compat.v1.reset_default_graph()
        tf.import_graph_def(gd, name="")
        g = tf.compat.v1.get_default_graph()
        coords = np.asarray(d["_coords_sorted"], dtype=np.float64)
        box3 = np.asarray(d["_box3"], dtype=np.float64)
        n_t = int((atype == 0).sum())
        feed = {g.get_tensor_by_name(k): v for k, v in {
            "t_coord:0": coords.reshape(-1),
            "t_box:0": np.diag(box3).reshape(-1),
            "t_type:0": atype.astype(np.int32),
            "t_natoms:0": np.array([nloc, nloc, n_t, nloc - n_t], np.int32),
            "t_mesh:0": np.zeros(6, np.int32)}.items()}
        gn = tf.gradients(tf.reduce_sum(g.get_tensor_by_name("o_energy:0")),
                          g.get_tensor_by_name("o_descriptor:0"))[0]
        sess = tf.compat.v1.Session()
        dD_ref = sess.run(gn, feed_dict=feed).reshape(nloc, -1)
        sess.close()
        _check("3 VJP dE/ddescriptor vs TF", res["dE_ddescriptor"], dD_ref,
               quiet=quiet)

    dR = sac.vjp(res["dE_ddescriptor"], R, atype)
    std = np.asarray(T[ir["geometry"]["normalization"]["std_tensor"]])
    F, V = geometry.force_virial(
        dR, np.asarray(d["o_rij"]).reshape(nloc, -1),
        np.asarray(d["o_nlist"]).reshape(nloc, -1), std, n_slots, n_dim,
        float(ir["geometry"]["cutoff"]), float(ir["geometry"]["cutoff_smoothing"]),
        atype)
    _check("4 force", F, np.asarray(d["o_force"]).reshape(nloc, 3), quiet=quiet)
    _check("4 virial", V, np.asarray(d["o_virial"]).reshape(3, 3), quiet=quiet)

    # finite differences on the IR forward itself
    rng = np.random.RandomState(0)
    eps = 1e-6
    j, k = int(rng.randint(0, nloc)), int(rng.randint(0, D.shape[1]))
    Dp, Dm = D.copy(), D.copy()
    Dp[j, k] += eps
    Dm[j, k] -= eps
    fd = (it.eval(Dp, atype)["energy"] - it.eval(Dm, atype)["energy"]) / (2 * eps)
    an = res["dE_ddescriptor"][j, k]
    RESULTS.append(("5 FD dE/dD[%d,%d]" % (j, k), abs(fd - an) < 1e-6 * max(1, abs(an)),
                    float(abs(fd - an)), 0.0, float(abs(an))))
    if not quiet:
        print("  %-34s fd=%.9f an=%.9f |d|=%.3e"
              % ("5 FD dE/dD[%d,%d]" % (j, k), fd, an, abs(fd - an)))

    j2, s2, c2 = (int(rng.randint(0, nloc)), int(rng.randint(0, n_slots)),
                  int(rng.randint(0, n_dim)))
    Rp, Rm = R.copy(), R.copy()
    Rp[j2, s2, c2] += eps
    Rm[j2, s2, c2] -= eps
    fd = (it.eval(sac.forward(Rp, atype), atype)["energy"]
          - it.eval(sac.forward(Rm, atype), atype)["energy"]) / (2 * eps)
    an = dR[j2, s2, c2]
    RESULTS.append(("5 FD dE/dR", abs(fd - an) < 1e-4 * max(1, abs(an)),
                    float(abs(fd - an)), 0.0, float(abs(an))))
    if not quiet:
        print("  %-34s fd=%.9f an=%.9f |d|=%.3e"
              % ("5 FD dE/dR[%d,%d,%d]" % (j2, s2, c2), fd, an, abs(fd - an)))

    nfail = sum(1 for r in RESULTS if not r[1])
    return {"label": label, "checks": len(RESULTS), "failed": nfail,
            "detail": [{"name": r[0], "ok": bool(r[1]), "max_abs": r[2],
                        "rel": r[3], "scale": r[4]} for r in RESULTS]}
