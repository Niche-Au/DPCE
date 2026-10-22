#!/usr/bin/env python
"""DPCE Model IR v2 -- schema, op table, validation and package I/O.

The IR expresses *model semantics*, never TensorFlow node names.  Names appear only
in `source_map.json`, for diagnostics and layer-by-layer comparison.

Package layout (a directory):

    model.dpce/
      model.ir.json       structure + tensor descriptors (offsets into tensors.bin)
      tensors.bin         raw little-endian tensor blob, 64-byte aligned
      source_map.json     ir node id -> source graph node name(s) + proof records
      verification.json   shape/type proofs, consumption proof, resource bounds

Design rules (from 指导_v3 §3.2 / §4.2):

  * dtype, polynomial order, channel/axis tiles  -> backend specialization key
  * M, axis, sum(sel), hidden widths             -> IR runtime values
  * ntypes, per-type sel, per-table grid         -> frozen at model load
  * layer count, DAG edges, activations          -> IR execution plan
  * natoms, per-type counts, edge count          -> dynamic per step
"""
import hashlib
import json
import os
import struct

import numpy as np

IR_VERSION = "dpce-ir/2.0"
IR_MAJOR = 2
IR_MINOR = 0

# Feature flags a model may declare in `required_features`.  A model may only be
# loaded by a runtime that knows every flag it requires; unknown *optional* features
# (absent from this set but also absent from `required_features`) are ignorable.
KNOWN_FEATURES = frozenset({
    "tabulated_embedding",     # per-table grids, TabulateFusion* family
    "mlp_embedding",           # nested edge-embedding sub-DAG
    "output_affine",           # E = E*std[type] + bias[type]
    "atom_bias",               # E += t_bias_atom_e[type]
    "valid_type_mask",         # MaskByValidType
    "residual_fitting",        # idt residual links inside the fitting net
})

# --------------------------------------------------------------------------
# op table.  `arity` = -1 means variadic.  `kind` groups ops for the planner.
# --------------------------------------------------------------------------
OPS = {
    # --- model inputs (leaf) ------------------------------------------------
    "Input":            dict(kind="leaf", arity=0),
    "Const":            dict(kind="leaf", arity=0),
    # --- generic energy DAG -------------------------------------------------
    "Linear":           dict(kind="energy", arity=1),   # x @ W^T + b
    "Bias":             dict(kind="energy", arity=1),
    "Tanh":             dict(kind="energy", arity=1),
    "Sigmoid":          dict(kind="energy", arity=1),
    "SiLU":             dict(kind="energy", arity=1),
    "Add":              dict(kind="energy", arity=2),
    "Mul":              dict(kind="energy", arity=2),
    "Sub":              dict(kind="energy", arity=2),
    "Div":              dict(kind="energy", arity=2),
    "ScaleShift":       dict(kind="energy", arity=1),   # x*scale[type] + shift[type]
    "Concat":           dict(kind="energy", arity=-1),
    "Slice":            dict(kind="energy", arity=1),
    "Reshape":          dict(kind="energy", arity=1),
    "Transpose":        dict(kind="energy", arity=1),
    "GatherByType":     dict(kind="energy", arity=1),   # rows whose atom type == t
    "MaskByValidType":  dict(kind="energy", arity=1),
    "SumAtomicEnergy":  dict(kind="energy", arity=1),
    # --- descriptor / embedding (structural) -------------------------------
    "SeAContract":      dict(kind="descriptor", arity=1),
    "TabulatedEmbedding": dict(kind="embedding", arity=1),
    "MLPEmbedding":     dict(kind="embedding", arity=1),
}

# ops whose forward is linear in the *atoms* axis (used by the planner)
ATOM_AXIS_OPS = {"Linear", "Bias", "Tanh", "Sigmoid", "SiLU", "ScaleShift",
                 "MaskByValidType", "Reshape", "Add", "Mul", "Sub", "Div",
                 "Concat", "Slice", "Transpose", "SumAtomicEnergy"}


class IRError(Exception):
    pass


class UnsupportedOp(IRError):
    """Raised when the frontend meets a node it cannot lower to IR."""


# --------------------------------------------------------------------------
# tensors
# --------------------------------------------------------------------------
DTYPES = {"float64": "<f8", "float32": "<f4", "int32": "<i4", "int64": "<i8",
          "bool": "u1"}


class TensorStore:
    """Raw little-endian blob + per-tensor offset/shape/dtype/sha256."""

    ALIGN = 64

    def __init__(self):
        self.records = []          # list of dicts
        self._data = bytearray()

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr)
        dt = arr.dtype.name
        if dt not in DTYPES:
            raise IRError("unsupported tensor dtype %s for %s" % (dt, name))
        raw = arr.tobytes()
        pad = (-len(self._data)) % self.ALIGN
        self._data += b"\0" * pad
        off = len(self._data)
        self._data += raw
        rec = {"id": len(self.records), "name": name, "dtype": dt,
               "shape": list(arr.shape), "offset": off, "nbytes": len(raw),
               "sha256": hashlib.sha256(raw).hexdigest()}
        self.records.append(rec)
        return rec["id"]

    def write(self, path):
        with open(path, "wb") as f:
            f.write(bytes(self._data))

    def read_blob(self):
        """Decode the in-memory blob into {tensor_id: ndarray}."""
        blob = np.frombuffer(bytes(self._data), dtype=np.uint8)
        out = {}
        for rec in self.records:
            dt = np.dtype(DTYPES[rec["dtype"]])
            n = int(np.prod(rec["shape"])) if rec["shape"] else 1
            a = blob[rec["offset"]:rec["offset"] + rec["nbytes"]].view(dt)[:n]
            out[rec["id"]] = a.reshape(rec["shape"]).copy()
        return out

    @staticmethod
    def read(ir, binpath):
        blob = np.fromfile(binpath, dtype=np.uint8)
        out = {}
        for rec in ir["tensors"]:
            dt = np.dtype(DTYPES[rec["dtype"]])
            n = int(np.prod(rec["shape"])) if rec["shape"] else 1
            a = blob[rec["offset"]:rec["offset"] + rec["nbytes"]].view(dt)[:n]
            out[rec["id"]] = a.reshape(rec["shape"]).copy()
        return out


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def check_compatibility(ir):
    """Major/minor versioning + required-feature gate (指导_v3 §6.1).

    unknown major  -> reject.
    minor newer than this runtime -> reject (a newer minor may add required
        semantics this runtime cannot honour).
    a required feature this runtime does not know -> reject.
    """
    import re
    ver = ir.get("schema_version")
    m = re.match(r"^dpce-ir/(\d+)\.(\d+)$", str(ver))
    if not m:
        raise IRError("malformed schema_version %r" % (ver,))
    major, minor = int(m.group(1)), int(m.group(2))
    if major != IR_MAJOR:
        raise IRError("unsupported IR major version %d (this runtime: %d)"
                      % (major, IR_MAJOR))
    if minor > IR_MINOR:
        raise IRError("IR minor version %d is newer than this runtime (%d)"
                      % (minor, IR_MINOR))
    req = set(ir.get("required_features") or [])
    unknown = req - KNOWN_FEATURES
    if unknown:
        raise IRError("model requires unsupported features: %s" % sorted(unknown))
    return {"major": major, "minor": minor, "features": sorted(req)}


def validate(ir):
    """Static validation.  Returns a list of human-readable proof strings.

    Raises IRError on any structural problem.  This is the 'shape/type
    inference + validation' stage of 指导_v3 §3.3 -- the runtime only ever sees
    an IR that passed here.
    """
    proofs = []
    ver = check_compatibility(ir)
    proofs.append("schema %s (major %d minor %d), required_features=%s"
                  % (ir["schema_version"], ver["major"], ver["minor"],
                     sorted(ir.get("required_features", []))))

    tensors = {t["id"]: t for t in ir["tensors"]}
    if len(tensors) != len(ir["tensors"]):
        raise IRError("duplicate tensor id")

    nodes = ir["dag"]["nodes"]
    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise IRError("duplicate node id")
    idx = {nid: i for i, nid in enumerate(ids)}

    # acyclicity + topological order
    for i, n in enumerate(nodes):
        for src in n.get("inputs", []):
            if src not in idx:
                raise IRError("node %s references unknown input %s" % (n["id"], src))
            if idx[src] >= i:
                raise IRError("node %s is not in topological order (input %s)"
                              % (n["id"], src))

    # op + arity + attrs
    for n in nodes:
        op = n["op"]
        if op not in OPS:
            raise IRError("unknown op %r in node %s" % (op, n["id"]))
        ar = OPS[op]["arity"]
        ni = len(n.get("inputs", []))
        if ar >= 0 and ni != ar:
            raise IRError("op %s (node %s) expects %d inputs, got %d"
                          % (op, n["id"], ar, ni))
        if op == "Const":
            if n["attrs"]["tensor"] not in tensors:
                raise IRError("node %s references unknown tensor %s"
                              % (n["id"], n["attrs"]["tensor"]))
        if op in ("Linear", "Bias", "ScaleShift"):
            for k in ("tensor",) if op != "ScaleShift" else ("scale", "shift"):
                tid = n["attrs"][k]
                if tid is not None and tid not in tensors:
                    raise IRError("node %s references unknown tensor %s" % (n["id"], tid))
        if op in ("GatherByType",):
            t = n["attrs"].get("type")
            if not isinstance(t, int) or not (0 <= t < ir["model"]["ntypes"]):
                raise IRError("node %s: gather type %r out of range" % (n["id"], t))
        if op == "TabulatedEmbedding":
            tid = n["attrs"]["table"]
            if tid not in tensors:
                raise IRError("node %s references unknown table tensor %s" % (n["id"], tid))
            ti = n["attrs"]["table_info"]
            nseg = n["attrs"]["n_segments"]
            ch = n["attrs"]["channels"]
            order = n["attrs"]["order"]
            shp = tensors[tid]["shape"]
            if shp != [nseg, ch * (order + 1)]:
                raise IRError("table %s shape %s inconsistent with n_segments=%d "
                              "channels=%d order=%d" % (tid, shp, nseg, ch, order))
            lo, up, mx, s0, s1 = ti[0], ti[1], ti[2], ti[3], ti[4]
            want = int((up - lo) / s0) + int((mx - up) / s1)
            if want != nseg:
                raise IRError("table %s grid inconsistent: table_info implies %d "
                              "segments, node says %d" % (tid, want, nseg))
            proofs.append("table tensor %d: %d segments x %d channels x order %d, "
                          "grid [%g,%g) step %g / [%g,%g) step %g"
                          % (tid, nseg, ch, order, lo, up, s0, up, mx, s1))

    # inputs / outputs
    for k in ("inputs", "outputs"):
        if k not in ir["dag"]:
            raise IRError("dag.%s missing" % k)
    for nm, nid in ir["dag"]["inputs"].items():
        if nid not in idx:
            raise IRError("dag.inputs[%s] -> unknown node %s" % (nm, nid))
    for nm, nid in ir["dag"]["outputs"].items():
        if nid not in idx:
            raise IRError("dag.outputs[%s] -> unknown node %s" % (nm, nid))
    if "atom_energy" not in ir["dag"]["outputs"]:
        raise IRError("dag.outputs.atom_energy is mandatory")

    # every non-output node must be consumed
    consumed = set()
    for n in nodes:
        consumed.update(n.get("inputs", []))
    for n in nodes:
        if n["id"] in ir["dag"]["outputs"].values():
            continue
        if n["id"] in ir["dag"]["inputs"].values():
            continue
        if n["id"] not in consumed:
            raise IRError("node %s (%s) is dead -- not consumed by any node"
                          % (n["id"], n["op"]))

    # type-map / per-type tables
    ntypes = ir["model"]["ntypes"]
    if len(ir["model"]["type_map"]) != ntypes:
        raise IRError("type_map length != ntypes")
    if len(ir["geometry"]["sel"]) != ntypes:
        raise IRError("sel length != ntypes")
    for t in ir["embedding"].get("tables", []):
        if not (0 <= t["center_type"] < ntypes and 0 <= t["neighbor_type"] < ntypes):
            raise IRError("table (center=%r,neighbor=%r) is out of range for ntypes=%d"
                          % (t.get("center_type"), t.get("neighbor_type"), ntypes))
    for gr in ir["embedding"].get("groups", []):
        if not (0 <= gr["center_type"] < ntypes and 0 <= gr["neighbor_type"] < ntypes):
            raise IRError("embedding group has out-of-range (center,neighbor) type")
        sub = gr["subdag"]
        _validate_subdag(sub, tensors, "embedding(%d,%d)"
                         % (gr["center_type"], gr["neighbor_type"]))
        proofs.append("embedding(%d,%d): %d sub-DAG nodes, input %r"
                      % (gr["center_type"], gr["neighbor_type"],
                         len(sub["nodes"]), gr.get("input")))
    if ir["embedding"]["kind"] not in ("tabulated", "mlp"):
        raise IRError("unknown embedding kind %r" % ir["embedding"]["kind"])
    return proofs


def _validate_subdag(sd, tensors, tag):
    nodes = sd["nodes"]
    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise IRError("%s: duplicate sub-DAG node id" % tag)
    idx = {nid: i for i, nid in enumerate(ids)}
    for i, n in enumerate(nodes):
        op = n["op"]
        if op not in OPS:
            raise IRError("%s: unknown op %r" % (tag, op))
        for src in n.get("inputs", []):
            if src not in idx:
                raise IRError("%s: node %s references unknown input %s"
                              % (tag, n["id"], src))
            if idx[src] >= i:
                raise IRError("%s: sub-DAG is not topologically ordered" % tag)
        if op == "Const" and n["attrs"]["tensor"] not in tensors:
            raise IRError("%s: node %s references unknown tensor" % (tag, n["id"]))
        if op in ("Linear", "Bias") and n["attrs"]["tensor"] not in tensors:
            raise IRError("%s: node %s references unknown tensor" % (tag, n["id"]))
    for nm, nid in sd["inputs"].items():
        if nid not in idx:
            raise IRError("%s: input %r -> unknown node" % (tag, nm))
    for nm, nid in sd["outputs"].items():
        if nid not in idx:
            raise IRError("%s: output %r -> unknown node" % (tag, nm))
    consumed = set()
    for n in nodes:
        consumed.update(n.get("inputs", []))
    for n in nodes:
        if n["id"] in sd["outputs"].values() or n["id"] in sd["inputs"].values():
            continue
        if n["id"] not in consumed:
            raise IRError("%s: node %s (%s) is dead" % (tag, n["id"], n["op"]))


# --------------------------------------------------------------------------
# package I/O
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# resource bounds (指导_v3 §6.3: a model file is external input, never trusted)
# --------------------------------------------------------------------------
LIMITS = {
    "max_nodes": 20000,
    "max_subdag_nodes": 2000,
    "max_types": 32,
    "max_tables": 4096,
    "max_tensor_elems": 1 << 30,
    "max_total_bytes": 1 << 34,          # 16 GiB
    "max_descriptor_dim": 1 << 20,
    "max_channels": 4096,
    "max_axis": 256,
    "max_layers": 512,
}


def check_resources(ir, blob_size=None, tensors=None):
    """Validate every offset/length/shape and enforce hard resource limits.

    Returns a dict of measured sizes.  Raises IRError on anything out of bounds.
    """
    out = {}
    n_types = ir["model"]["ntypes"]
    if not (0 < n_types <= LIMITS["max_types"]):
        raise IRError("ntypes %d out of range" % n_types)
    if len(ir["dag"]["nodes"]) > LIMITS["max_nodes"]:
        raise IRError("too many nodes: %d" % len(ir["dag"]["nodes"]))
    if len(ir["geometry"]["sel"]) != n_types:
        raise IRError("sel length != ntypes")
    if any(int(s) < 0 for s in ir["geometry"]["sel"]):
        raise IRError("negative sel")
    if int(ir["geometry"]["n_channels"]) > LIMITS["max_channels"]:
        raise IRError("channels too large")
    if int(ir["geometry"]["axis_neuron"]) > LIMITS["max_axis"]:
        raise IRError("axis_neuron too large")
    if int(ir["geometry"]["descriptor_dim"]) > LIMITS["max_descriptor_dim"]:
        raise IRError("descriptor dim too large")
    if float(ir["geometry"]["cutoff"]) <= 0:
        raise IRError("non-positive cutoff")

    # tables / embedding sub-DAGs
    emb = ir["embedding"]
    if emb["kind"] == "tabulated":
        if len(emb["tables"]) > LIMITS["max_tables"]:
            raise IRError("too many tables")
        for t in emb["tables"]:
            ti = t["table_info"]
            if len(ti) != 6:
                raise IRError("table_info must have 6 entries")
            if not (ti[3] > 0 and ti[4] > 0):
                raise IRError("table strides must be positive")
            if not (ti[0] < ti[1] < ti[2]):
                raise IRError("table_info bounds are not increasing")
            n_seg = int(t["n_segments"])
            ch = int(t["channels"])
            order = int(t["order"])
            want = int((ti[1] - ti[0]) / ti[3]) + int((ti[2] - ti[1]) / ti[4])
            if want != n_seg:
                raise IRError("table grid inconsistent (%d vs %d)" % (want, n_seg))
            if n_seg * ch * (order + 1) > LIMITS["max_tensor_elems"]:
                raise IRError("table too large")
    else:
        for gr in emb["groups"]:
            if len(gr["subdag"]["nodes"]) > LIMITS["max_subdag_nodes"]:
                raise IRError("embedding sub-DAG too large")
            if len(gr["subdag"]["nodes"]) > LIMITS["max_layers"] * 4:
                raise IRError("embedding sub-DAG too deep")

    # normalisation statistics
    norm = ir["geometry"]["normalization"]
    if tensors is not None:
        for key in ("avg_tensor", "std_tensor"):
            if key not in norm:
                raise IRError("missing descriptor statistic %s" % key)
            a = np.asarray(tensors[norm[key]], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                raise IRError("%s contains non-finite values" % key)
        std = np.asarray(tensors[norm["std_tensor"]], dtype=np.float64)
        if np.any(std <= 0):
            raise IRError("descriptor std must be positive")
    if not (float(norm["divisor"]) > 0):
        raise IRError("normalisation divisor must be positive")

    # tensors: offsets, lengths, dtypes, finiteness
    total = 0
    seen_off = []
    for t in ir["tensors"]:
        if t["dtype"] not in DTYPES:
            raise IRError("tensor %s has unsupported dtype %s" % (t["name"], t["dtype"]))
        n = 1
        for d in t["shape"]:
            d = int(d)
            if d < 0:
                raise IRError("tensor %s has a negative dimension" % t["name"])
            n *= d
            if n > LIMITS["max_tensor_elems"]:
                raise IRError("tensor %s is too large" % t["name"])
        esz = np.dtype(DTYPES[t["dtype"]]).itemsize
        if n * esz != t["nbytes"]:
            raise IRError("tensor %s: shape*itemsize != nbytes" % t["name"])
        if t["offset"] < 0 or t["offset"] % TensorStore.ALIGN:
            raise IRError("tensor %s has a misaligned offset" % t["name"])
        if blob_size is not None and t["offset"] + t["nbytes"] > blob_size:
            raise IRError("tensor %s runs past the end of the blob" % t["name"])
        seen_off.append((t["offset"], t["offset"] + t["nbytes"], t["name"]))
        total += t["nbytes"]
        if tensors is not None and t["dtype"] == "float64":
            a = np.asarray(tensors[t["id"]], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                raise IRError("tensor %s contains non-finite values" % t["name"])
    seen_off.sort()
    for i in range(1, len(seen_off)):
        if seen_off[i][0] < seen_off[i - 1][1]:
            raise IRError("tensors %s and %s overlap"
                          % (seen_off[i - 1][2], seen_off[i][2]))
    if total > LIMITS["max_total_bytes"]:
        raise IRError("tensor blob too large: %d bytes" % total)

    out["n_nodes"] = len(ir["dag"]["nodes"])
    out["n_tensors"] = len(ir["tensors"])
    out["tensor_bytes"] = total
    out["descriptor_dim"] = int(ir["geometry"]["descriptor_dim"])
    out["n_slots"] = int(ir["geometry"]["n_slots"])
    return out


def _jdefault(o):
    """Symbolic integers are serialised by name so the runtime can bind them."""
    if type(o).__name__ == "Sym":
        return {"$sym": o.e}
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError("cannot serialise %r" % (type(o),))


def save_package(ir, store, source_map, verification, outdir):
    os.makedirs(outdir, exist_ok=True)
    ir = dict(ir)
    ir["tensors"] = store.records
    store.write(os.path.join(outdir, "tensors.bin"))
    with open(os.path.join(outdir, "model.ir.json"), "w") as f:
        json.dump(ir, f, indent=1, sort_keys=False, default=_jdefault)
    with open(os.path.join(outdir, "source_map.json"), "w") as f:
        json.dump(source_map, f, indent=1, default=_jdefault)
    with open(os.path.join(outdir, "verification.json"), "w") as f:
        json.dump(verification, f, indent=1, default=_jdefault)
    return outdir


def bind_shape(shape, symvals):
    """Resolve a serialised shape (ints or {'$sym': expr}) to concrete ints.

    `symvals` maps symbol names to concrete values, e.g. {"n": 2592, "nt0": 864}.
    Expressions are evaluated against that map with python's `eval` on a restricted
    namespace -- the expressions are produced by our own shape algebra, never by the
    model file.
    """
    out = []
    for d in shape:
        if isinstance(d, dict) and "$sym" in d:
            e = d["$sym"]
            try:
                out.append(int(e))
            except ValueError:
                out.append(int(eval(e, {"__builtins__": {}}, dict(symvals))))
        else:
            out.append(int(d))
    return out


def load_package(path):
    with open(os.path.join(path, "model.ir.json")) as f:
        ir = json.load(f)
    T = TensorStore.read(ir, os.path.join(path, "tensors.bin"))
    smap = {}
    p = os.path.join(path, "source_map.json")
    if os.path.exists(p):
        with open(p) as f:
            smap = json.load(f)
    return ir, T, smap
