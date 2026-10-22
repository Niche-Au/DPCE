#!/usr/bin/env python
"""v1 `model.cbin` -> DPCE Model IR v2 compatibility importer (指导_v3 §6.2).

`model.cbin` is the flat little-endian float64 file the v1.4 C runtime reads
directly (`tools/export_model.py: export_cbin`).  It is *not* a general model
format: the layout hard-codes two types, four tables, a single `table_info`, a
fixed 1500-point grid and a three-layer fitting net with a fixed tensor order.

This module keeps it as a **compatibility importer** -- the future semantic
interface is IR v2.  It refuses anything the format cannot express rather than
guessing, and it never modifies the v1 binary.

Layout (all little-endian; every read is bounds-checked):

    u32 magic ('DPCE'), u32 version
    i32 hdr[10]   = {ntypes, n_slots, sel[0..7]}
    f64 rcut, rcut_smth
    f64 table_info[6]
    i32 last_layer_size
    f64 t_avg[ntypes * n_slots * n_dim]
    f64 t_std[ntypes * n_slots * n_dim]
    f64 table[ct][nb]   (ct-major, n_grid * last_layer_size * 6)
    f64 w0[ct], w1[ct], w2[ct], b0[ct], b1[ct], i1[ct], b2[ct], i2[ct],
        wf[ct], bf[ct]
"""
import hashlib
import json
import os
import struct

import numpy as np

from .schema import IR_VERSION, IRError, TensorStore, check_resources, validate

MAGIC = 0x44455043          # "DPCE"
SUPPORTED_VERSIONS = (1,)
N_DIM = 4


class Cursor:
    """Bounds-checked little-endian reader."""

    def __init__(self, blob, path):
        self.b = blob
        self.p = 0
        self.path = path

    def take(self, fmt, count=1):
        sz = struct.calcsize(fmt) * count
        if self.p + sz > len(self.b):
            raise IRError("cbin %s truncated at offset %d (needed %d bytes, %d left)"
                          % (self.path, self.p, sz, len(self.b) - self.p))
        vals = struct.unpack_from("<" + fmt * count, self.b, self.p)
        self.p += sz
        return vals

    def f64(self, n):
        return np.frombuffer(self.b, dtype="<f8", count=n, offset=self.p) \
            if self._ok(n * 8) else self._fail(n * 8)

    def _ok(self, sz):
        if self.p + sz > len(self.b):
            return False
        return True

    def _fail(self, sz):
        raise IRError("cbin %s truncated at offset %d (needed %d bytes, %d left)"
                      % (self.path, self.p, sz, len(self.b) - self.p))

    def arr(self, n):
        a = self.f64(n).copy()
        self.p += n * 8
        return a


def _need(manifest, cond, msg):
    if not cond:
        raise IRError("model.cbin cannot express this model: %s" % msg)


def import_cbin(manifest_path, cbin_path, source_graph_sha256=None):
    """-> (ir, store, source_map, verification).  Raises IRError on anything the
    flat format cannot represent."""
    with open(manifest_path) as f:
        man = json.load(f)
    blob = open(cbin_path, "rb").read()
    sem = man.get("semantics") or {}

    magic, version = struct.unpack_from("<II", blob, 0)
    if magic != MAGIC:
        raise IRError("model.cbin magic 0x%08x != 0x%08X" % (magic, MAGIC))
    if version not in SUPPORTED_VERSIONS:
        raise IRError("model.cbin version %d unsupported (known: %s)"
                      % (version, SUPPORTED_VERSIONS))

    c = Cursor(blob, cbin_path)
    c.take("II")
    hdr = c.take("i", 10)
    ntypes, n_slots = int(hdr[0]), int(hdr[1])
    sel = [int(x) for x in hdr[2:10]][:ntypes]
    rcut, rcut_smth = c.take("d", 2)
    table_info = list(c.take("d", 6))
    (lls,) = c.take("i")

    # ---- the flat format's hard limits, checked against the manifest -------
    _need(man, 1 <= ntypes <= 8, "header ntypes %d out of 1..8" % ntypes)
    _need(man, sum(sel) == n_slots, "sel %s does not sum to n_slots %d" % (sel, n_slots))
    _need(man, int(sem.get("ntypes", -1)) == ntypes,
          "manifest ntypes %s != header %d" % (sem.get("ntypes"), ntypes))
    dsel = [int(x) for x in sem["descriptor"]["sel"]]
    _need(man, dsel == sel, "manifest sel %s != header %s" % (dsel, sel))
    ti = [float(x) for x in sem["tables"]["table_info"]]
    _need(man, all(abs(a - b) < 1e-12 for a, b in zip(ti, table_info)),
          "manifest table_info %s != header %s" % (ti, table_info))
    _need(man, int(sem["tables"]["last_layer_size"]) == lls,
          "manifest last_layer_size != header %d" % lls)
    _need(man, abs(float(sem["descriptor"]["rcut_r"]) - rcut) < 1e-12
          and abs(float(sem["descriptor"]["rcut_r_smth"]) - rcut_smth) < 1e-12,
          "manifest cutoff differs from the header")

    n_grid = int((table_info[1] - table_info[0]) / table_info[3]) \
        + int((table_info[2] - table_info[1]) / table_info[4])
    _need(man, n_grid > 0, "table_info implies %d segments" % n_grid)

    st = TensorStore()
    sem_d = sem["descriptor"]
    avg_shape = list(sem_d["t_avg"]["shape"])
    std_shape = list(sem_d["t_std"]["shape"])
    _need(man, avg_shape == [ntypes, n_slots * N_DIM] and std_shape == avg_shape,
          "descriptor statistics shape %s/%s != [%d,%d]"
          % (avg_shape, std_shape, ntypes, n_slots * N_DIM))

    t_avg = c.arr(ntypes * n_slots * N_DIM).reshape(ntypes, n_slots * N_DIM)
    t_std = c.arr(ntypes * n_slots * N_DIM).reshape(ntypes, n_slots * N_DIM)

    tables = []
    entries = {(int(e["center_type"]), int(e["neighbor_type"])): e
               for e in sem["tables"]["entries"]}
    for ct in range(ntypes):
        for nb in range(ntypes):
            a = c.arr(n_grid * lls * 6).reshape(n_grid, lls * 6)
            ent = entries.get((ct, nb))
            if ent is None:
                raise IRError("manifest has no table entry for (%d,%d)" % (ct, nb))
            _need(man, list(ent["tensor"]["shape"]) == [n_grid, lls * 6],
                  "table (%d,%d) shape %s != [%d,%d]"
                  % (ct, nb, ent["tensor"]["shape"], n_grid, lls * 6))
            tables.append({"center_type": ct, "neighbor_type": nb,
                           "table_info": table_info, "n_segments": n_grid,
                           "channels": lls, "order": 5,
                           "tensor": st.add("table_%d_%d" % (ct, nb), a)})

    nets = sem["fitting"]["nets"]
    by_name = {t["name"]: t for t in man["tensors"]}

    def shape_of(ct, sec, key):
        """Shapes come from the manifest: the flat blob carries no shape info."""
        if sec == "final_layer":
            nm = "final_layer_type_%d/%s" % (ct, key)
            if nm not in by_name:
                raise IRError("manifest has no tensor %r" % nm)
            return list(by_name[nm]["shape"])
        try:
            return list(nets[str(ct)][sec][key]["shape"])
        except KeyError:
            raise IRError("manifest fitting net %d is missing %s/%s"
                          % (ct, sec, key))

    def w(ct, sec, key, want):
        shp = shape_of(ct, sec, key)
        _need(man, shp == want, "%s/%s/%s shape %s != %s"
              % (ct, sec, key, shp, want))
        return st.add("net%d_%s_%s" % (ct, sec, key),
                      c.arr(int(np.prod(want))).reshape(want))

    # tensor order must match export_cbin() exactly
    W = {}
    hidden = []
    for ct in range(ntypes):
        hidden.append(shape_of(ct, "layer_0", "matrix"))
    if len({tuple(h) for h in hidden}) != 1:
        raise IRError("the flat format requires every type to share the same "
                      "fitting widths, got %s" % hidden)
    d_in, h0 = hidden[0]
    _need(man, shape_of(0, "layer_1", "matrix") == [h0, h0]
          and shape_of(0, "layer_2", "matrix") == [h0, h0],
          "the flat format requires a 3-layer square fitting net")
    _need(man, d_in % lls == 0,
          "fitting input width %d is not a multiple of the channel count %d"
          % (d_in, lls))

    for sec in ("layer_0", "layer_1", "layer_2"):
        for ct in range(ntypes):
            W[(ct, sec, "matrix")] = w(ct, sec, "matrix",
                                       shape_of(ct, sec, "matrix"))
    for sec, key, shp in (("layer_0", "bias", [h0]), ("layer_1", "bias", [h0]),
                          ("layer_1", "idt", [h0]), ("layer_2", "bias", [h0]),
                          ("layer_2", "idt", [h0])):
        for ct in range(ntypes):
            W[(ct, sec, key)] = w(ct, sec, key, shp)
    for ct in range(ntypes):
        W[(ct, "final", "matrix")] = w(ct, "final_layer", "matrix",
                                       shape_of(ct, "final_layer", "matrix"))
    for ct in range(ntypes):
        W[(ct, "final", "bias")] = w(ct, "final_layer", "bias",
                                     shape_of(ct, "final_layer", "bias"))
    if c.p != len(blob):
        raise IRError("model.cbin has %d trailing bytes (parsed %d of %d)"
                      % (len(blob) - c.p, c.p, len(blob)))

    # ---- build the IR (same shape the graph frontend produces for v1) ------
    nodes, nid = [], [0]
    src = {}

    def emit(op, inputs, attrs, source):
        i = "c%d" % nid[0]
        nid[0] += 1
        nodes.append({"id": i, "op": op, "inputs": list(inputs), "attrs": attrs})
        src[i] = list(source)
        return i

    desc = emit("Input", [], {"name": "descriptor", "shape": ["n", d_in]},
                ["model.cbin:descriptor"])
    typ = emit("Input", [], {"name": "type", "shape": ["n"]},
               ["model.cbin:type"])
    outs = []
    for ct in range(ntypes):
        g = emit("GatherByType", [desc], {"type": ct},
                 ["model.cbin:center_type_%d" % ct])
        # Bias is emitted as Const+Add so that the DAG is *identical* to the one the
        # GraphDef frontend produces -- the planner then sees the same plan for both
        # importers, which is what G2's compatibility requirement is about.
        def dense(x, wkey, bkey, wname, bname):
            y = emit("Linear", [x], {"tensor": W[wkey], "transpose_w": False,
                                     "transpose_x": False}, ["model.cbin:" + wname])
            bc = emit("Const", [], {"tensor": W[bkey]}, ["model.cbin:" + bname])
            return emit("Add", [y, bc], {}, ["model.cbin:" + bname + "_add"])

        h = dense(g, (ct, "layer_0", "matrix"), (ct, "layer_0", "bias"),
                  "w0_%d" % ct, "b0_%d" % ct)
        h = emit("Tanh", [h], {}, ["model.cbin:act0_%d" % ct])
        h_prev = h
        for li, sec in ((1, "layer_1"), (2, "layer_2")):
            z = dense(h_prev, (ct, sec, "matrix"), (ct, sec, "bias"),
                      "w%d_%d" % (li, ct), "b%d_%d" % (li, ct))
            z = emit("Tanh", [z], {}, ["model.cbin:act%d_%d" % (li, ct)])
            ic = emit("Const", [], {"tensor": W[(ct, sec, "idt")]},
                      ["model.cbin:i%d_%d" % (li, ct)])
            z = emit("Mul", [z, ic], {}, ["model.cbin:idt_%d_%d" % (li, ct)])
            h_prev = emit("Add", [h_prev, z], {},
                          ["model.cbin:residual%d_%d" % (li, ct)])
        e = dense(h_prev, (ct, "final", "matrix"), (ct, "final", "bias"),
                  "wf_%d" % ct, "bf_%d" % ct)
        outs.append(emit("Reshape", [e], {"shape": [{"$sym": "nt%d" % ct}]},
                         ["model.cbin:reshape_%d" % ct]))
    cat = emit("Concat", outs, {"axis": 0}, ["model.cbin:concat"])
    tot = emit("SumAtomicEnergy", [cat], {}, ["model.cbin:total"])

    axis = int(sem.get("descriptor", {}).get("axis_neuron", 0)) or 16
    ch = lls
    _need(man, ch * axis == d_in,
          "cannot infer M/axis from fitting input width %d" % d_in)

    ir = {
        "schema_version": IR_VERSION,
        "required_features": [],
        "source": {"format": "dpce-cbin-v1", "path": os.path.abspath(cbin_path),
                   "sha256": hashlib.sha256(blob).hexdigest(),
                   "manifest": os.path.abspath(manifest_path),
                   "manifest_sha256": hashlib.sha256(open(manifest_path, "rb")
                                                     .read()).hexdigest(),
                   "source_graph_sha256": source_graph_sha256,
                   "n_nodes": len(nodes)},
        "model": {"family": "se_e2_a", "representation": "tabulated",
                  "type_map": list(sem.get("type_map") or
                                   ["T%d" % i for i in range(ntypes)]),
                  "ntypes": ntypes, "dtype_policy": "float64",
                  "nframes_policy": "single",
                  "outputs": ["atom_energy", "energy"]},
        "geometry": {"cutoff": rcut, "cutoff_smoothing": rcut_smth,
                     "type_count": ntypes, "sel": sel, "type_one_side": False,
                     "exclude_types": [], "coordinate_components": 3,
                     "n_slots": n_slots, "axis_neuron": axis, "n_dim": N_DIM,
                     "n_channels": ch, "descriptor_dim": ch * axis,
                     "normalization": {"avg": "descrpt_attr/t_avg",
                                       "std": "descrpt_attr/t_std",
                                       "divisor": float(n_slots),
                                       "avg_tensor": st.add("t_avg", t_avg),
                                       "std_tensor": st.add("t_std", t_std)}},
        "embedding": {"kind": "tabulated", "tables": tables},
        "dag": {"inputs": {"descriptor": desc, "type": typ},
                "outputs": {"atom_energy": cat, "energy": tot},
                "nodes": nodes},
        "fitting": {"dag_nodes": len(nodes), "source": "model.cbin",
                    "hidden_width": h0},
        "tensors": st.records,
    }
    proofs = validate(ir)
    res = check_resources(ir, blob_size=len(st._data), tensors=st.read_blob())
    verification = {"proofs": proofs, "resources": res,
                    "cbin_bytes": len(blob), "cbin_parsed_bytes": c.p}
    return ir, st, src, verification
