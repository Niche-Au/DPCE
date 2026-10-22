#!/usr/bin/env python
"""G0 read-only asset audit for DPCE IR v3 round.

For each graph:
  * SHA-256 / size / node count / op histogram
  * embedded training script (type_map, descriptor/fitting hyper-params)
  * backward slice from o_energy / o_force / o_virial  (the "energy subgraph")
  * op histogram + Const inventory of that slice
  * TabulateFusion* nodes with per-table grid attributes
  * residual branch detection

Writes results/g0/graph_audit.json.  Read-only w.r.t. the .pb files.
"""
import hashlib
import json
import os
import sys
from collections import Counter, OrderedDict

import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.paths import ROOT, GRAPHS as _P     # noqa: E402

GRAPHS = OrderedDict([
    ("v1_water_compress", _P["v1"]),
    ("new_residual_compress", _P["newC"]),
    ("new_residual_plain", _P["newP"]),
])

OUT_DIR = os.path.join(ROOT, "results", "g0")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_graph(path):
    gd = tf.GraphDef()
    with open(path, "rb") as f:
        gd.ParseFromString(f.read())
    return gd


def const_value(node):
    """Decode a Const node's tensor into a numpy array (or None if huge)."""
    t = node.attr["value"].tensor
    dt = tf.as_dtype(t.dtype)
    shape = [d.size for d in t.tensor_shape.dim]
    n = int(np.prod(shape)) if shape else 1
    if t.tensor_content:
        arr = np.frombuffer(t.tensor_content, dtype=dt.as_numpy_dtype)
    elif dt == tf.string:
        return {"dtype": "string", "shape": shape,
                "values": [s.decode("utf-8", "replace") for s in t.string_val]}
    else:
        field = {tf.float64: "double_val", tf.float32: "float_val",
                 tf.int32: "int_val", tf.int64: "int64_val",
                 tf.bool: "bool_val"}.get(dt)
        if field is None:
            return {"dtype": dt.name, "shape": shape, "values": None}
        arr = np.array(getattr(t, field), dtype=dt.as_numpy_dtype)
    if arr.size != n:
        return {"dtype": dt.name, "shape": shape, "values": None,
                "note": "size mismatch %d vs %d" % (arr.size, n)}
    return {"dtype": dt.name, "shape": shape, "values": arr}


def small(v, limit=24):
    if v is None:
        return None
    a = np.asarray(v)
    if a.dtype.kind in "fiu":
        flat = a.ravel()
        if flat.size <= limit:
            return [float(x) if a.dtype.kind == "f" else int(x) for x in flat]
        return {"min": float(flat.min()), "max": float(flat.max()),
                "mean": float(flat.mean()), "n": int(flat.size)}
    return str(v)[:200]


def backward_slice(gd, roots):
    """Nodes reachable backwards from roots (by node name)."""
    by_name = {n.name: n for n in gd.node}
    seen = set()
    stack = [r for r in roots if r in by_name]
    missing = [r for r in roots if r not in by_name]
    while stack:
        nm = stack.pop()
        if nm in seen:
            continue
        seen.add(nm)
        for inp in by_name[nm].input:
            nm2 = inp.lstrip("^")
            if nm2 in by_name:
                stack.append(nm2)
    return seen, missing


def audit(name, path):
    rec = {"name": name, "path": path}
    rec["size"] = os.path.getsize(path)
    rec["sha256"] = sha256_file(path)
    gd = load_graph(path)
    rec["n_nodes"] = len(gd.node)
    rec["op_hist_all"] = dict(Counter(n.op for n in gd.node).most_common())

    # ---- embedded training script -------------------------------------
    ts = None
    for n in gd.node:
        if n.name == "train_attr/training_script":
            ts = const_value(n)
            break
    cfg = None
    if ts and isinstance(ts.get("values"), list) and ts["values"]:
        try:
            cfg = json.loads(ts["values"][0])
        except Exception as e:  # noqa
            cfg = {"_parse_error": str(e)}
    rec["has_training_script"] = cfg is not None
    if cfg:
        rec["model_def_script"] = cfg
        m = cfg.get("model", {})
        d = m.get("descriptor", {})
        f = m.get("fitting_net", {})
        rec["type_map"] = m.get("type_map")
        rec["ntypes"] = len(m.get("type_map") or [])
        rec["descriptor_summary"] = {
            k: d.get(k) for k in
            ("type", "sel", "rcut", "rcut_smth", "ntypes", "axis_neuron",
             "neuron", "resnet_dt", "type_one_side", "exclude_types",
             "set_davg_zero", "precision", "activation_function", "seed")
            if k in d}
        rec["fitting_summary"] = {
            k: f.get(k) for k in
            ("type", "neuron", "resnet_dt", "activation_function",
             "precision", "numb_fparam", "numb_aparam", "dim_descrpt",
             "residual_net", "residual_config")
            if k in f}

    # ---- roots --------------------------------------------------------
    names = set(n.name for n in gd.node)
    roots = [r for r in ("o_energy", "o_force", "o_virial", "o_atom_energy",
                         "o_atom_virial", "o_descriptor") if r in names]
    rec["roots_present"] = roots
    sl, missing = backward_slice(gd, roots)
    rec["slice_missing_roots"] = missing
    rec["n_nodes_energy_slice"] = len(sl)
    by_name = {n.name: n for n in gd.node}
    rec["op_hist_slice"] = dict(
        Counter(by_name[x].op for x in sl).most_common())

    # ---- Const inventory inside the slice -----------------------------
    consts = []
    for x in sorted(sl):
        n = by_name[x]
        if n.op != "Const":
            continue
        v = const_value(n)
        e = {"name": n.name, "shape": v["shape"], "dtype": v["dtype"]}
        if v["dtype"] == "string":
            e["n_strings"] = len(v["values"])
        else:
            e["preview"] = small(v.get("values"))
        consts.append(e)
    rec["consts_in_slice"] = consts

    # ---- TabulateFusion* nodes ---------------------------------------
    tabs = []
    for x in sorted(sl):
        n = by_name[x]
        if not n.op.startswith("TabulateFusion"):
            continue
        e = {"name": n.name, "op": n.op, "inputs": list(n.input)}
        for k, a in n.attr.items():
            try:
                if a.HasField("list"):
                    lv = a.list
                    if len(lv.i):
                        e["attr_" + k] = list(lv.i)
                    elif len(lv.f):
                        e["attr_" + k] = list(lv.f)
                    elif len(lv.s):
                        e["attr_" + k] = [s.decode() for s in lv.s]
                elif a.HasField("i"):
                    e["attr_" + k] = a.i
                elif a.HasField("f"):
                    e["attr_" + k] = a.f
                elif a.HasField("b"):
                    e["attr_" + k] = a.b
                elif a.HasField("type"):
                    e["attr_" + k] = tf.as_dtype(a.type).name
                elif a.HasField("shape"):
                    e["attr_" + k] = [d.size for d in a.shape.dim]
            except Exception:
                pass
        # shapes of the table inputs
        for i, iname in enumerate(n.input):
            if iname in by_name and by_name[iname].op == "Const":
                v = const_value(by_name[iname])
                e["input%d_shape" % i] = v["shape"]
                e["input%d_dtype" % i] = v["dtype"]
        tabs.append(e)
    rec["tabulate_nodes"] = tabs

    # ---- per-table grid (from Const 'table_info'-like tensors) --------
    grids = []
    for c in consts:
        nm = c["name"]
        if "table_info" in nm.lower() or "table_info" in nm:
            grids.append(c)
    rec["table_info_consts"] = grids

    # ---- residual branch ---------------------------------------------
    resid = [x for x in sl if "residual" in x.lower()]
    rec["residual_nodes"] = sorted(resid)

    # ---- type / bias / std consts ------------------------------------
    special = {}
    for key in ("t_bias_atom_e", "t_out_bias", "t_out_std", "t_avg", "t_std",
                "idt", "min_nbor_dist"):
        hits = [x for x in sl if key in x]
        if hits:
            special[key] = sorted(hits)
    rec["special_consts"] = special

    return rec


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = OrderedDict()
    for name, path in GRAPHS.items():
        print("=== %s : %s" % (name, path), flush=True)
        r = audit(name, path)
        out[name] = r
        print("   nodes=%d  slice=%d  sha=%s" %
              (r["n_nodes"], r["n_nodes_energy_slice"], r["sha256"][:16]),
              flush=True)
    with open(os.path.join(OUT_DIR, "graph_audit.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("wrote", os.path.join(OUT_DIR, "graph_audit.json"))


if __name__ == "__main__":
    main()
