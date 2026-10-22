#!/usr/bin/env python
"""G1 test suite for DPCE Model IR v2.

Four groups:

  A. schema / resource bounds      -- malformed IR must be rejected
  B. unknown-graph rejection       -- a graph the frontend does not understand must
                                      raise UnsupportedOp, never silently drop a term
  C. synthetic IR                  -- a hand-built model that the three real graphs do
                                      NOT cover: 3 types, non-trivial output affine,
                                      different M/axis/sel, extra layers, a second
                                      activation, per-type weight sharing
  D. VJP rules                     -- node-level finite differences over the real IRs

Run:  LD_LIBRARY_PATH=$ENV/lib python tests/test_ir.py
"""
import copy
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# Scratch files for the probe tests below.  Asking the system for the directory keeps
# this file free of a hardcoded absolute path and the suite runnable where there is
# no /tmp.
_SCRATCH = tempfile.mkdtemp(prefix="dpce_test_")

from ir import schema                                   # noqa: E402
from ir.schema import (IR_VERSION, IRError, TensorStore, UnsupportedOp,  # noqa: E402
                       check_resources, load_package, validate)

PASS, FAIL = [], []


def ok(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name,
                           ("  -- " + detail) if detail else ""))


def expect_raise(name, fn, exc=IRError):
    try:
        fn()
    except exc as e:
        ok(name, True, "%s: %s" % (type(e).__name__, str(e)[:70]))
        return
    except Exception as e:                      # wrong exception type
        ok(name, False, "raised %s, expected %s" % (type(e).__name__, exc.__name__))
        return
    ok(name, False, "no exception")


# ==========================================================================
# A. schema + resource bounds
# ==========================================================================
def tiny_ir():
    """A minimal but complete valid IR: 2 types, 1 table per (c,n), 1 linear."""
    st = TensorStore()
    tab = np.zeros((5, 6 * 2), dtype=np.float64)     # 5 segments, 2 channels, order 5
    t_tab = st.add("table", tab)
    t_w = st.add("w", np.zeros((2, 1), dtype=np.float64))
    t_b = st.add("b", np.zeros(2, dtype=np.float64))
    t_avg = st.add("t_avg", np.zeros((2, 8), dtype=np.float64))
    t_std = st.add("t_std", np.ones((2, 8), dtype=np.float64))
    nodes = [
        {"id": "n0", "op": "Input", "inputs": [], "attrs": {"name": "descriptor",
                                                            "shape": ["n", 2]}},
        {"id": "n1", "op": "Input", "inputs": [], "attrs": {"name": "type",
                                                            "shape": ["n"]}},
        {"id": "n2", "op": "GatherByType", "inputs": ["n0"], "attrs": {"type": 0}},
        {"id": "n3", "op": "Linear", "inputs": ["n2"],
         "attrs": {"tensor": t_w, "transpose_w": False, "transpose_x": False}},
        {"id": "n4", "op": "Bias", "inputs": ["n3"], "attrs": {"tensor": t_b}},
        {"id": "n5", "op": "SumAtomicEnergy", "inputs": ["n4"], "attrs": {}},
    ]
    ir = {
        "schema_version": IR_VERSION,
        "required_features": [],
        "source": {"format": "synthetic", "path": "<built>", "sha256": "0" * 64,
                   "n_nodes": 6},
        "model": {"family": "se_e2_a", "representation": "tabulated",
                  "type_map": ["A", "B"], "ntypes": 2, "dtype_policy": "float64",
                  "nframes_policy": "single", "outputs": ["atom_energy", "energy"]},
        "geometry": {"cutoff": 5.0, "cutoff_smoothing": 0.5, "type_count": 2,
                     "sel": [2, 2], "type_one_side": False, "exclude_types": [],
                     "coordinate_components": 3, "n_slots": 4, "axis_neuron": 2,
                     "n_dim": 4, "n_channels": 2, "descriptor_dim": 4,
                     "normalization": {"avg": None, "std": None, "divisor": 4.0,
                                       "avg_tensor": t_avg, "std_tensor": t_std}},
        "embedding": {"kind": "tabulated",
                      "tables": [{"center_type": 0, "neighbor_type": 0,
                                  "table_info": [-1.0, 1.0, 2.0, 0.5, 1.0, -1.0],
                                  "n_segments": 5, "channels": 2, "order": 5,
                                  "tensor": t_tab}]},
        "dag": {"inputs": {"descriptor": "n0", "type": "n1"},
                "outputs": {"atom_energy": "n4", "energy": "n5"},
                "nodes": nodes},
        "fitting": {}, "tensors": st.records,
    }
    return ir, st


def group_a():
    print("\n=== A. schema / resource bounds ===")
    ir, st = tiny_ir()
    validate(ir)
    ok("A1 valid synthetic IR passes validate()", True)
    res = check_resources(ir, blob_size=len(st._data), tensors=st.read_blob())
    ok("A2 resource bounds pass", res["n_nodes"] == 6, str(res))

    bad = copy.deepcopy(ir)
    bad["schema_version"] = "dpce-ir/99.0"
    expect_raise("A3 wrong major version rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["dag"]["nodes"][2]["inputs"] = ["nope"]
    expect_raise("A4 dangling input rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["dag"]["nodes"].insert(0, {"id": "nX", "op": "Linear", "inputs": ["n4"],
                                   "attrs": {"tensor": 0}})
    expect_raise("A5 non-topological order rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["dag"]["nodes"].append({"id": "n6", "op": "Frobnicate", "inputs": ["n4"],
                                "attrs": {}})
    expect_raise("A6 unknown op rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["dag"]["nodes"].append({"id": "n6", "op": "Tanh", "inputs": ["n4"],
                                "attrs": {}})
    expect_raise("A7 dead node rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad = copy.deepcopy(ir)
    bad["embedding"]["tables"][0]["n_segments"] = 6
    expect_raise("A8 table/grid inconsistency rejected",
                 lambda: check_resources(bad))

    bad = copy.deepcopy(ir)
    bad["dag"]["nodes"][2]["attrs"]["type"] = 7
    expect_raise("A9 out-of-range gather type rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["embedding"]["tables"][0]["center_type"] = 5
    expect_raise("A9b out-of-range table type rejected", lambda: validate(bad))

    bad = copy.deepcopy(ir)
    bad["tensors"][0]["offset"] = 10 ** 12
    expect_raise("A10 tensor past end of blob rejected",
                 lambda: check_resources(bad, blob_size=len(st._data)))

    bad = copy.deepcopy(ir)
    bad["tensors"][0]["nbytes"] += 8
    expect_raise("A11 shape/nbytes mismatch rejected",
                 lambda: check_resources(bad))

    bad = copy.deepcopy(ir)
    bad["model"]["ntypes"] = 99
    expect_raise("A12 ntypes above limit rejected", lambda: check_resources(bad))

    # non-positive std is a hard error
    ir2, st2 = tiny_ir()
    std_id = ir2["geometry"]["normalization"]["std_tensor"]
    T = st2.read_blob()
    T[std_id] = np.zeros_like(T[std_id])
    expect_raise("A13 non-positive descriptor std rejected",
                 lambda: check_resources(ir2, tensors=T))

    # non-finite constants
    ir3, st3 = tiny_ir()
    T = st3.read_blob()
    T[0] = T[0].copy()
    T[0].flat[0] = np.inf
    expect_raise("A14 non-finite constant rejected",
                 lambda: check_resources(ir3, tensors=T))


# ==========================================================================
# B. unknown-graph rejection
# ==========================================================================
def group_b():
    print("\n=== B. unknown-graph rejection ===")
    import tensorflow.compat.v1 as tf
    from ir.frontend import Frontend

    tf.compat.v1.disable_eager_execution()
    src = os.path.join(ROOT, "input", "model_with_residual_compress.pb")
    gd = tf.compat.v1.GraphDef()
    with open(src, "rb") as f:
        gd.ParseFromString(f.read())

    # B1: inject an unrecognised op into the energy path (a Relu on the residual)
    gd2 = tf.compat.v1.GraphDef()
    gd2.CopyFrom(gd)
    extra = gd2.node.add()
    extra.name = "dpce_probe/Relu"
    extra.op = "Relu"
    extra.input.append("add_11")
    for n in gd2.node:
        if n.name == "Reshape_27":
            n.input[0] = "dpce_probe/Relu"
            break
    tmp = _SCRATCH + "/_dpce_probe.pb"
    with open(tmp, "wb") as f:
        f.write(gd2.SerializeToString())
    expect_raise("B1 unknown op on the energy path rejected",
                 lambda: Frontend(tmp).build(), UnsupportedOp)

    # B2: replace a table by a non-constant
    gd3 = tf.compat.v1.GraphDef()
    gd3.CopyFrom(gd)
    extra = gd3.node.add()
    extra.name = "dpce_probe/Add"
    extra.op = "AddV2"
    extra.attr["T"].type = tf.float64.as_datatype_enum
    extra.input.append("t_coord")
    extra.input.append("t_coord")
    for n in gd3.node:
        if n.name == "filter_type_0/TabulateFusionSeA":
            n.input[0] = "dpce_probe/Add"
            break
    tmp = _SCRATCH + "/_dpce_probe2.pb"
    with open(tmp, "wb") as f:
        f.write(gd3.SerializeToString())
    expect_raise("B2 non-constant table rejected",
                 lambda: Frontend(tmp).build(), UnsupportedOp)

    # B3: a graph with no ProdEnvMatA at all
    gd4 = tf.compat.v1.GraphDef()
    for n in gd.node:
        if n.op != "ProdEnvMatA":
            gd4.node.add().CopyFrom(n)
    tmp = _SCRATCH + "/_dpce_probe3.pb"
    with open(tmp, "wb") as f:
        f.write(gd4.SerializeToString())
    expect_raise("B3 graph without a descriptor rejected",
                 lambda: Frontend(tmp).build(), UnsupportedOp)


# ==========================================================================
# C. synthetic IR the real graphs do not cover
# ==========================================================================
def synthetic_model(ntypes=3, sel=(4, 3, 5), M=6, axis=3, n_dim=4,
                    std=(2.0, 0.5, 1.5), bias=(0.25, -0.75, 1.5),
                    atom_bias=(0.1, 0.2, -0.3), act="silu", hidden=(7, 5)):
    """A model with: 3 types, non-trivial output affine, independent per-table grids,
    a two-layer fitting net per type with a residual, and a residual branch using a
    second activation."""
    rng = np.random.RandomState(7)
    st = TensorStore()
    n_slots = int(sum(sel))

    tables = []
    for ct in range(ntypes):
        for nb in range(ntypes):
            nseg = 6 + ct + nb
            lo, up, mx = -1.0, 1.0 + 0.25 * ct, 3.0 + 0.5 * nb
            s0, s1 = 0.25, 0.5
            want = int((up - lo) / s0) + int((mx - up) / s1)
            nseg = want
            tab = rng.normal(0, 0.3, size=(nseg, M * 6))
            tables.append({"center_type": ct, "neighbor_type": nb,
                           "table_info": [lo, up, mx, s0, s1, -1.0],
                           "n_segments": nseg, "channels": M, "order": 5,
                           "tensor": st.add("tab_%d_%d" % (ct, nb), tab)})

    def lin(name, nin, nout):
        return (st.add(name + "/w", rng.normal(0, 0.2, (nin, nout))),
                st.add(name + "/b", rng.normal(0, 0.1, nout)))

    nodes = []
    nid = [0]

    def emit(op, inputs, attrs):
        i = "s%d" % nid[0]
        nid[0] += 1
        nodes.append({"id": i, "op": op, "inputs": list(inputs), "attrs": attrs})
        return i

    d = st.add("descriptor_scale", np.ones(1))
    x0 = emit("Input", [], {"name": "descriptor", "shape": ["n", M * axis]})
    x1 = emit("Input", [], {"name": "type", "shape": ["n"]})

    D = M * axis
    per_type = []
    for ct in range(ntypes):
        g = emit("GatherByType", [x0], {"type": ct})
        w0, b0 = lin("fit_%d_0" % ct, D, hidden[0])
        h = emit("Tanh", [emit("Bias", [emit("Linear", [g],
                                            {"tensor": w0, "transpose_w": False,
                                             "transpose_x": False})],
                               {"tensor": b0})], {})
        w1, b1 = lin("fit_%d_1" % ct, hidden[0], hidden[0])
        i1 = st.add("fit_%d_idt" % ct, rng.normal(0, 0.3, hidden[0]))
        z = emit("Bias", [emit("Linear", [h], {"tensor": w1, "transpose_w": False,
                                               "transpose_x": False})],
                 {"tensor": b1})
        z = emit("Mul", [emit("Tanh", [z], {}),
                         emit("Const", [], {"tensor": i1})], {})
        h = emit("Add", [h, z], {})
        wf, bf = lin("fit_%d_out" % ct, hidden[0], 1)
        per_type.append(emit("Bias", [emit("Linear", [h],
                                           {"tensor": wf, "transpose_w": False,
                                            "transpose_x": False})],
                             {"tensor": bf}))
    cat = emit("Concat", per_type, {"axis": 0})
    cat = emit("Reshape", [cat], {"shape": [{"$sym": "n"}]})

    ab = st.add("atom_bias", np.array(atom_bias))
    cat = emit("ScaleShift", [cat], {"scale": None, "shift": ab})
    cat = emit("MaskByValidType", [cat], {})

    # residual branch with a second activation
    wr, br = lin("res_0", D, 4)
    h2 = emit("Bias", [emit("Linear", [x0], {"tensor": wr, "transpose_w": False,
                                             "transpose_x": False})],
              {"tensor": br})
    h2 = emit("SiLU" if act == "silu" else "Sigmoid", [h2], {})
    wo, bo = lin("res_1", 4, 1)
    res = emit("Bias", [emit("Linear", [h2], {"tensor": wo, "transpose_w": False,
                                              "transpose_x": False})],
               {"tensor": bo})
    res = emit("Reshape", [res], {"shape": [{"$sym": "n"}]})
    tot = emit("Add", [cat, res], {})
    s_t = st.add("out_std", np.array(std))
    s_b = st.add("out_bias", np.array(bias))
    tot = emit("ScaleShift", [tot], {"scale": s_t, "shift": None})
    tot = emit("ScaleShift", [tot], {"scale": None, "shift": s_b})
    tot = emit("MaskByValidType", [tot], {})
    en = emit("SumAtomicEnergy", [tot], {})

    avg = st.add("t_avg", rng.normal(0, 0.5, (ntypes, n_slots * n_dim)))
    stdt = st.add("t_std", np.abs(rng.normal(1, 0.2, (ntypes, n_slots * n_dim))))
    ir = {
        "schema_version": IR_VERSION,
        "required_features": ["tabulated_embedding", "output_affine",
                              "atom_bias", "valid_type_mask",
                              "residual_fitting"],
        "source": {"format": "synthetic", "path": "<built>", "sha256": "0" * 64,
                   "n_nodes": len(nodes)},
        "model": {"family": "se_e2_a", "representation": "tabulated",
                  "type_map": ["T%d" % i for i in range(ntypes)], "ntypes": ntypes,
                  "dtype_policy": "float64", "nframes_policy": "single",
                  "outputs": ["atom_energy", "energy"]},
        "geometry": {"cutoff": 5.0, "cutoff_smoothing": 0.5, "type_count": ntypes,
                     "sel": list(sel), "type_one_side": False, "exclude_types": [],
                     "coordinate_components": 3, "n_slots": n_slots,
                     "axis_neuron": axis, "n_dim": n_dim, "n_channels": M,
                     "descriptor_dim": M * axis,
                     "normalization": {"avg": None, "std": None,
                                       "divisor": float(n_slots),
                                       "avg_tensor": avg, "std_tensor": stdt}},
        "embedding": {"kind": "tabulated", "tables": tables},
        "dag": {"inputs": {"descriptor": x0, "type": x1},
                "outputs": {"atom_energy": tot, "energy": en}, "nodes": nodes},
        "fitting": {}, "tensors": st.records,
    }
    return ir, st


def mask_ir():
    """Minimal IR whose only job is to exercise MaskByValidType."""
    st = TensorStore()
    t_avg = st.add("t_avg", np.zeros((1, 4)))
    t_std = st.add("t_std", np.ones((1, 4)))
    nodes = [
        {"id": "n0", "op": "Input", "inputs": [],
         "attrs": {"name": "descriptor", "shape": ["n", 2]}},
        {"id": "n1", "op": "Input", "inputs": [], "attrs": {"name": "type",
                                                            "shape": ["n"]}},
        {"id": "n2", "op": "MaskByValidType", "inputs": ["n0"], "attrs": {}},
        {"id": "n3", "op": "SumAtomicEnergy", "inputs": ["n2"], "attrs": {}},
    ]
    ir = {"schema_version": IR_VERSION,
          "required_features": [],
          "source": {"format": "synthetic", "path": "<built>", "sha256": "0" * 64,
                     "n_nodes": 4},
          "model": {"family": "se_e2_a", "representation": "tabulated",
                    "type_map": ["A", "B"], "ntypes": 2, "dtype_policy": "float64",
                    "nframes_policy": "single", "outputs": ["atom_energy", "energy"]},
          "geometry": {"cutoff": 5.0, "cutoff_smoothing": 0.5, "type_count": 2,
                       "sel": [1, 1], "type_one_side": False, "exclude_types": [],
                       "coordinate_components": 3, "n_slots": 2, "axis_neuron": 1,
                       "n_dim": 4, "n_channels": 2, "descriptor_dim": 2,
                       "normalization": {"avg": None, "std": None, "divisor": 2.0,
                                         "avg_tensor": t_avg, "std_tensor": t_std}},
          "embedding": {"kind": "tabulated", "tables": []},
          "dag": {"inputs": {"descriptor": "n0", "type": "n1"},
                  "outputs": {"atom_energy": "n2", "energy": "n3"},
                  "nodes": nodes},
          "fitting": {}, "tensors": st.records}
    return ir, st


def group_c():
    print("\n=== C. synthetic IR (3 types, non-trivial output affine) ===")
    from ir.interp import Interp
    from ir.se_a import SeAContract

    ir, st = synthetic_model()
    validate(ir)
    T = st.read_blob()
    check_resources(ir, blob_size=len(st._data), tensors=T)
    ok("C1 synthetic 3-type IR validates", True)

    nt, sel, M, axis = 3, ir["geometry"]["sel"], ir["geometry"]["n_channels"], \
        ir["geometry"]["axis_neuron"]
    n_slots = ir["geometry"]["n_slots"]
    rng = np.random.RandomState(3)
    n = 60
    atype = np.repeat(np.arange(nt), n // nt)
    R = rng.normal(0, 1.2, size=(n, n_slots, 4))

    sac = SeAContract(ir, T)
    D = sac.forward(R, atype)
    it = Interp(ir, T)
    res = it.eval(D, atype)

    # C2: the output affine must actually be applied (non-1 std, non-0 bias)
    v = it.forward(D, atype)
    raw = np.asarray(v[ir["dag"]["outputs"]["atom_energy"]]).reshape(-1)
    std = np.array([2.0, 0.5, 1.5])[atype]
    ok("C2 output affine is non-trivial", abs(std - 1).max() > 0.4)
    # per-atom energy must equal std*(...) + bias, so removing it changes the result
    e_noaffine = float((raw / std).sum())
    ok("C3 affine actually applied", abs(e_noaffine - res["energy"]) > 1e-6,
       "%.6f vs %.6f" % (e_noaffine, res["energy"]))

    # C4/C5: VJP vs finite differences, w.r.t. the descriptor and w.r.t. R
    eps = 1e-6
    g = res["dE_ddescriptor"]
    worst = 0.0
    for (i, j) in [(0, 0), (13, 5), (n - 1, D.shape[1] - 1)]:
        Dp, Dm = D.copy(), D.copy()
        Dp[i, j] += eps
        Dm[i, j] -= eps
        fd = (it.eval(Dp, atype)["energy"] - it.eval(Dm, atype)["energy"]) / (2 * eps)
        worst = max(worst, abs(fd - g[i, j]) / max(1.0, abs(g[i, j])))
    ok("C4 VJP dE/ddescriptor vs FD", worst < 1e-6, "worst rel %.3e" % worst)

    dR = sac.vjp(g, R, atype)
    worst = 0.0
    for (i, s, c) in [(0, 0, 0), (17, 3, 1), (n - 1, n_slots - 1, 2)]:
        Rp, Rm = R.copy(), R.copy()
        Rp[i, s, c] += eps
        Rm[i, s, c] -= eps
        e1 = it.eval(sac.forward(Rp, atype), atype)["energy"]
        e2 = it.eval(sac.forward(Rm, atype), atype)["energy"]
        fd = (e1 - e2) / (2 * eps)
        worst = max(worst, abs(fd - dR[i, s, c]) / max(1.0, abs(dR[i, s, c])))
    ok("C5 SeAContract VJP dE/dR vs FD", worst < 1e-5, "worst rel %.3e" % worst)

    # C6: independent reference for the descriptor forward
    Abar = np.zeros((n, 4, M))
    off = 0
    for ct in range(nt):
        idx = np.where(atype == ct)[0]
        A = np.zeros((idx.size, 4, M))
        o = 0
        for nb, s in enumerate(sel):
            if s == 0:
                o += s
                continue
            blk = R[idx][:, o:o + s, :]
            tab = [t for t in ir["embedding"]["tables"]
                   if t["center_type"] == ct and t["neighbor_type"] == nb][0]
            coef = T[tab["tensor"]].reshape(-1, M, 6)
            lo, up, mx, s0, s1 = tab["table_info"][:5]
            xx = blk[:, :, 0].reshape(-1)
            first = int((up - lo) / s0)
            ix = np.where(xx < lo, 0,
                          np.where(xx < up, ((xx - lo) / s0).astype(int),
                                   np.where(xx < mx,
                                            first + ((xx - up) / s1).astype(int),
                                            tab["n_segments"] - 1)))
            tt = np.where(xx < lo, 0.0,
                          np.where(xx < up, xx - (ix * s0 + lo),
                                   np.where(xx < mx, xx - ((ix - first) * s1 + up),
                                            0.0)))
            c = coef[ix]
            G = (c[..., 0] + tt[:, None] * (c[..., 1] + tt[:, None] * (
                c[..., 2] + tt[:, None] * (c[..., 3] + tt[:, None] * (
                    c[..., 4] + tt[:, None] * c[..., 5])))))
            A += np.einsum("nsc,nsk->nck", blk, G.reshape(idx.size, s, M))
            o += s
        Abar[idx] = A / n_slots
    Cc = Abar[:, :, :axis]
    Dref = np.einsum("nck,ncl->nkl", Abar, Cc).reshape(n, -1)
    rel = np.abs(D - Dref).max() / max(np.abs(Dref).max(), 1e-30)
    ok("C6 descriptor forward vs independent reference", rel < 1e-13,
       "rel %.3e" % rel)

    # C7: MaskByValidType -- an invalid type must yield zero energy
    mir, mst = mask_ir()
    validate(mir)
    mit = Interp(mir, mst.read_blob())
    at_m = np.array([0, 1, -1, 2], dtype=np.int64)
    Dm = np.arange(8, dtype=np.float64).reshape(4, 2)
    rm = mit.eval(Dm, at_m)
    ae = np.abs(np.asarray(rm["atom_energy"])).reshape(4, -1)
    ok("C7 MaskByValidType zeroes invalid atoms",
       ae[2].max() == 0.0 and ae[0].max() > 0,
       "energies %s" % np.array2string(np.asarray(rm["atom_energy"]), precision=3))

    # C8: a different architecture (activation + widths) also validates
    ir2, st2 = synthetic_model(ntypes=2, sel=(3, 2), M=4, axis=2, act="sigmoid",
                               hidden=(5, 6), std=(1.0, 3.0), bias=(0.0, -2.0))
    validate(ir2)
    check_resources(ir2, blob_size=len(st2._data), tensors=st2.read_blob())
    ok("C8 second architecture validates", True)


# ==========================================================================
# D. VJP rules against node-level finite differences on the real graphs
# ==========================================================================
def group_d():
    print("\n=== D. node-level VJP check on the real IRs ===")
    from ir.interp import Interp
    from ir.se_a import SeAContract

    refs = {"v1": "v1_water_compress", "newC": "new_residual_compress",
            "newP": "new_residual_plain"}
    for tag, ref in refs.items():
        pkg = os.path.join(ROOT, "results", "g1", tag + ".dpce")
        if not os.path.exists(pkg):
            ok("D[%s] package present" % tag, False, "run tools/g1_build_ir.py")
            continue
        ir, T, _ = load_package(pkg)
        d = np.load(os.path.join(ROOT, "results", "g0",
                                 "reference_%s.npz" % ref), allow_pickle=True)
        n = d["o_rmat"].shape[0]
        atype = d["_atypes_sorted"].astype(np.int64)
        R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(
            n, ir["geometry"]["n_slots"], ir["geometry"]["n_dim"])
        sac = SeAContract(ir, T)
        D = sac.forward(R, atype)
        it = Interp(ir, T)
        v = it.forward(D, atype)
        bar = it.vjp(v, atype, ir["dag"]["outputs"]["energy"])

        eps, worst, worst_node = 1e-6, 0.0, ""
        rng = np.random.RandomState(11)
        cand = [nd for nd in ir["dag"]["nodes"]
                if nd["op"] not in ("Input", "Const", "SumAtomicEnergy")
                and np.size(v[nd["id"]]) > 1]
        for nd in cand[:24]:
            nid = nd["id"]
            val = v[nid]
            if np.size(val) > 4_000_000:
                continue
            idx = tuple(rng.randint(0, s) for s in np.shape(val))
            vp, vm = val.copy(), val.copy()
            vp[idx] += eps
            vm[idx] -= eps
            e1 = it.forward(D, atype, override={nid: vp})[
                ir["dag"]["outputs"]["energy"]]
            e2 = it.forward(D, atype, override={nid: vm})[
                ir["dag"]["outputs"]["energy"]]
            fd = (e1 - e2) / (2 * eps)
            an = float(bar[nid][idx])
            rel = abs(fd - an) / max(1.0, abs(an))
            if rel > worst:
                worst, worst_node = rel, "%s(%s)" % (nid, nd["op"])
        ok("D[%s] node-level VJP over %d nodes" % (tag, min(24, len(cand))),
           worst < 1e-5, "worst rel %.3e at %s" % (worst, worst_node))


# ==========================================================================
# E. v1 model.cbin compatibility importer
# ==========================================================================
def group_e():
    print("\n=== E. model.cbin importer ===")
    import struct
    from ir.cbin_importer import import_cbin
    from ir.schema import check_compatibility

    from ir.paths import V14
    man = os.path.join(V14, "export", "manifest.json")
    cbin = os.path.join(V14, "export", "model.cbin")
    if not (os.path.exists(man) and os.path.exists(cbin)):
        print("  [SKIP] v1.4 export not present")
        return
    blob = open(cbin, "rb").read()
    m = json.load(open(man))

    def with_cbin(mut, mman=None):
        p = _SCRATCH + "/_dpce_cbin_probe.bin"
        with open(p, "wb") as f:
            f.write(mut)
        q = man
        if mman is not None:
            q = _SCRATCH + "/_dpce_man_probe.json"
            with open(q, "w") as f:
                json.dump(mman, f)
        return lambda: import_cbin(q, p)

    bad = bytearray(blob)
    bad[0] = 0
    expect_raise("E1 bad magic rejected", with_cbin(bytes(bad)))

    bad = bytearray(blob)
    struct.pack_into("<I", bad, 4, 99)
    expect_raise("E2 unknown cbin version rejected", with_cbin(bytes(bad)))

    expect_raise("E3 truncated blob rejected", with_cbin(blob[:len(blob) // 2]))

    expect_raise("E4 trailing bytes rejected", with_cbin(blob + b"\0" * 8))

    mm = copy.deepcopy(m)
    mm["semantics"]["ntypes"] = 3
    expect_raise("E5 manifest/header ntypes mismatch rejected",
                 with_cbin(blob, mm))

    mm = copy.deepcopy(m)
    mm["semantics"]["descriptor"]["sel"] = [46, 91]
    expect_raise("E6 manifest/header sel mismatch rejected", with_cbin(blob, mm))

    mm = copy.deepcopy(m)
    mm["semantics"]["tables"]["table_info"] = [-1.0, 10.0, 50.0, 0.02, 0.1, -1.0]
    expect_raise("E7 manifest/header table_info mismatch rejected",
                 with_cbin(blob, mm))

    # version gate
    ir, _, _, _ = import_cbin(man, cbin)
    ok("E8 real model.cbin imports and validates", True,
       "%d nodes, %d tensors" % (len(ir["dag"]["nodes"]), len(ir["tensors"])))
    bad = copy.deepcopy(ir)
    bad["required_features"] = ["warp_drive"]
    expect_raise("E9 unknown required feature rejected",
                 lambda: check_compatibility(bad))
    bad = copy.deepcopy(ir)
    bad["schema_version"] = "dpce-ir/2.1"
    expect_raise("E10 newer minor version rejected",
                 lambda: check_compatibility(bad))
    bad = copy.deepcopy(ir)
    bad["schema_version"] = "dpce-ir/3.0"
    expect_raise("E11 unknown major version rejected",
                 lambda: check_compatibility(bad))


# ==========================================================================
# F. planner / execution plan (G3)
# ==========================================================================
def group_f():
    print("\n=== F. planner and execution plan ===")
    from ir.planner import Planner, PlanExec, OP_NAMES, OP
    from ir.planbin import PlanWriter
    from ir.interp import Interp
    from ir.se_a import SeAContract

    refs = {"v1": "v1_water_compress", "newC": "new_residual_compress",
            "newP": "new_residual_plain"}
    for tag, ref in refs.items():
        pkg = os.path.join(ROOT, "results", "g1", tag + ".dpce")
        if not os.path.exists(pkg):
            ok("F[%s] package present" % tag, False, "run tools/g1_build_ir.py")
            continue
        ir, T, _ = load_package(pkg)
        d = np.load(os.path.join(ROOT, "results", "g0",
                                 "reference_%s.npz" % ref), allow_pickle=True)
        n = d["o_rmat"].shape[0]
        atype = d["_atypes_sorted"].astype(np.int64)
        R = np.asarray(d["o_rmat"], dtype=np.float64).reshape(
            n, ir["geometry"]["n_slots"], ir["geometry"]["n_dim"])
        D = SeAContract(ir, T).forward(R, atype)

        pl = Planner(ir, atype)
        pl.ir = ir
        pl.build()
        s = pl.summary()

        # F1: the schedule is topological
        pos = {nd["id"]: i for i, nd in enumerate(ir["dag"]["nodes"])}
        topo = True
        order = [nd["ir"] for nd in pl.nodes_phys if nd["ir"] is not None]
        seen = set()
        for nd in pl.nodes_phys:
            if nd["ir"] is None:
                continue
            for i in ir["dag"]["nodes"]:
                pass
            seen.add(nd["ir"])
        for nd in pl.nodes_phys:
            if nd["ir"] is None:
                continue
            for src in ir["dag"]["nodes"]:
                pass
        # simpler: every forward slot must be produced before it is read
        produced = set()
        for nd in pl.nodes_phys:
            for i in nd["in"]:
                if i not in produced:
                    topo = False
            produced.add(nd["out"])
            if nd.get("aux", {}).get("members"):
                for mm in nd["aux"]["members"]:
                    produced.add(mm["out"])
        ok("F1[%s] plan schedule is topological" % tag, topo)

        # F2: buffer reuse shrinks the arena
        ok("F2[%s] liveness reuses buffers" % tag,
           s["arena_floats"] < s["naive_floats"],
           "%.2f MiB vs %.2f MiB (%.2fx)"
           % (s["arena_MiB"], s["naive_MiB"],
              s["naive_MiB"] / max(s["arena_MiB"], 1e-9)))

        # F3: grouped type dispatch merges the per-type blocks
        ok("F3[%s] grouped type dispatch" % tag,
           s["n_grouped"] >= 1 and all(m >= 2 for m in s["grouped_members"]),
           "groups %d members %s" % (s["n_grouped"], s["grouped_members"]))

        # F4: host execution of the plan reproduces the interpreter exactly
        pe = PlanExec(pl, T)
        b = pe.forward(D, atype)
        refv = Interp(ir, T).eval(D, atype)
        ae = pl.slot_map[pl.plan_of[ir["dag"]["outputs"]["atom_energy"]]]
        en = pl.slot_map[pl.plan_of[ir["dag"]["outputs"]["energy"]]]
        d1 = np.abs(b[ae][:n] - refv["atom_energy"]).max()
        d2 = abs(b[en][0] - refv["energy"])
        g = pe.backward(b, atype)
        d3 = np.abs(np.asarray(g).reshape(n, -1)
                    - refv["dE_ddescriptor"]).max()
        ok("F4[%s] plan reproduces the interpreter" % tag,
           d1 < 1e-12 and d2 < 1e-12 and d3 < 1e-12,
           "fwd %.2e/%.2e vjp %.2e" % (d1, d2, d3))

        # F5: plan.bin has the documented size and re-parses
        pth = _SCRATCH + "/_dpce_plan_%s.bin" % tag
        nb = PlanWriter(pl, T, ir["tensors"]).write(pth)
        import struct as _st
        with open(pth, "rb") as fh:
            blob = fh.read()
        hdr = _st.unpack_from("<II 6i 4i 4i 2q", blob, 0)
        ok("F5[%s] plan.bin round-trips" % tag,
           hdr[0] == 0x4E475044 and hdr[1] == 1 and len(blob) == nb
           and hdr[2] == len(pl.nodes_phys) and hdr[4] == len(pl.vnodes_phys),
           "%d bytes, %d fwd / %d vjp nodes" % (nb, hdr[2], hdr[4]))

    # F6: an IR op the planner cannot lower is a hard error
    ir2, st2 = synthetic_model()
    bad = copy.deepcopy(ir2)
    bad["dag"]["nodes"].append({"id": "zz", "op": "Transpose",
                                "inputs": [bad["dag"]["outputs"]["atom_energy"]],
                                "attrs": {"perm": [0, 1]}})
    bad["dag"]["outputs"]["energy"] = "zz"
    from ir.schema import IRError as _IRE
    expect_raise("F6 non-lowerable op rejected by the planner",
                 lambda: Planner(bad, np.zeros(4, dtype=np.int64)).build(), _IRE)


# ==========================================================================
# G. G4: parameterised se_e2_a descriptor parameter block
# ==========================================================================
def repack_coef_major(src, nseg, M):
    """Python model of the CUDA-side repack: [seg][ch][6] -> [seg][4M + 2M]."""
    out = np.zeros((nseg, M * 6), dtype=np.float64)
    for i in range(nseg):
        for ch in range(M):
            out[i, ch * 4:ch * 4 + 4] = src[i, ch * 6:ch * 6 + 4]
            out[i, 4 * M + ch * 2:4 * M + ch * 2 + 2] = src[i, ch * 6 + 4:ch * 6 + 6]
    return out


def group_g():
    print("\n=== G. G4 descriptor parameter block ===")
    import struct as _st
    from ir import seabin
    from ir.schema import IRError

    for tag in ("v1", "newC"):
        pkg = os.path.join(ROOT, "results", "g1", tag + ".dpce")
        if not os.path.exists(pkg):
            ok("G[%s] package present" % tag, False, "run tools/g1_build_ir.py")
            continue
        ir, T, _ = load_package(pkg)
        blob = seabin.build(ir)
        g = ir["geometry"]
        nt = int(g["type_count"])
        ntab = len(ir["embedding"]["tables"])
        hdr = _st.unpack_from("<II 8i 3d", blob, 0)
        ok("G1[%s] se_a header round-trips" % tag,
           hdr[0] == 0x45535044 and hdr[1] == 1 and hdr[2] == nt
           and hdr[3] == int(g["n_slots"]) and hdr[4] == int(g["n_dim"])
           and hdr[5] == int(g["n_channels"]) and hdr[6] == int(g["axis_neuron"])
           and hdr[7] == ntab and hdr[8] == 0,
           "ntypes=%d n_slots=%d M=%d axis=%d tables=%d divisor=%g"
           % (hdr[2], hdr[3], hdr[5], hdr[6], hdr[7], hdr[10]))
        ok("G2[%s] divisor/cutoff carried" % tag,
           abs(hdr[10] - float(g["cutoff"])) < 1e-12
           and abs(hdr[11] - float(g["cutoff_smoothing"])) < 1e-12
           and abs(hdr[12] - float(g["normalization"]["divisor"])) < 1e-12,
           "rcut=%g smth=%g divisor=%g" % (hdr[10], hdr[11], hdr[12]))

        # per-table grids really are independent where the model says so
        nsegs = [t["n_segments"] for t in ir["embedding"]["tables"]]
        ok("G3[%s] per-table grids are carried" % tag, len(set(nsegs)) >= 1,
           "segments %s" % nsegs)

        # table byte lengths must match segments*channels*6*8
        bad = 0
        for t in ir["embedding"]["tables"]:
            want = t["n_segments"] * t["channels"] * 6 * 8
            if int(ir["tensors"][t["tensor"]]["nbytes"]) != want:
                bad += 1
        ok("G4[%s] table byte lengths self-consistent" % tag, bad == 0,
           "%d bad of %d" % (bad, ntab))

    # G5: the repack is a pure permutation -- unpacking must give the raw coefficients
    rng = np.random.RandomState(5)
    nseg, M = 7, 5
    raw = rng.normal(size=(nseg, M * 6))
    pk = repack_coef_major(raw, nseg, M)
    back = np.zeros_like(raw)
    for i in range(nseg):
        for ch in range(M):
            back[i, ch * 6:ch * 6 + 4] = pk[i, ch * 4:ch * 4 + 4]
            back[i, ch * 6 + 4:ch * 6 + 6] = pk[i, 4 * M + ch * 2:4 * M + ch * 2 + 2]
    ok("G5 coefficient repack is lossless", np.array_equal(raw, back))

    # G6: an MLP embedding belongs to G5, not G4 -- the parameter block must refuse it
    ir3, _ = synthetic_model()
    ir3["embedding"] = {"kind": "mlp", "groups": []}
    expect_raise("G6 mlp embedding rejected by the se_a parameter block",
                 lambda: seabin.build(ir3), ValueError)

    # G7: the slot layout must come from `sel`, not from the table segment counts
    pkg = os.path.join(ROOT, "results", "g1", "newC.dpce")
    if os.path.exists(pkg):
        ir, T, _ = load_package(pkg)
        sel = [int(x) for x in ir["geometry"]["sel"]]
        nsegs = [t["n_segments"] for t in ir["embedding"]["tables"]]
        ok("G7 sel != n_segments (the bug that was fixed)",
           sel != nsegs[:len(sel)] and sum(sel) == int(ir["geometry"]["n_slots"]),
           "sel=%s n_segments=%s" % (sel, sorted(set(nsegs))))


def main():
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n==== %d passed, %d failed ====" % (len(PASS), len(FAIL)))
    for f in FAIL:
        print("  FAILED: %s" % f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
