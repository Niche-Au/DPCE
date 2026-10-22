#!/usr/bin/env python
"""Serialise the se_e2_a descriptor parameters for the generic CUDA backend (G4).

Everything the descriptor kernel needs is a *run-time value* here: ntypes, per-neighbour
`sel`, `M`, `axis`, `n_dim`, the cutoff pair, the normalisation divisor, and one grid
descriptor **per table** (center type, neighbour type, `table_info`, segment count).
Nothing is a compile-time constant of the backend, which is what 指导_v3 §4.2 asks for.

Layout (little-endian):

    header  u32 magic 'DPSE', u32 version
            i32 ntypes, n_slots, n_dim, M, axis, n_tables, kind, pad
            f64 rcut, rcut_smth, divisor
    i32 sel[ntypes]
    i32 tab_ct[n_tables], tab_nb[n_tables], tab_nseg[n_tables], tab_ch[n_tables]
    f64 tab_ti[n_tables][6]
    i64 tab_off[n_tables]          byte offset of the table in tensors.bin
    i64 avg_off, std_off           byte offsets of t_avg / t_std
    i64 tab_bytes[n_tables]        byte length of each table
"""
import struct

import numpy as np

MAGIC = 0x45535044          # "DPSE"
VERSION = 1
KIND_TABULATED, KIND_MLP = 0, 1


def _off_of(ir, tid):
    return int(ir["tensors"][tid]["offset"])


def _bytes_of(ir, tid):
    return int(ir["tensors"][tid]["nbytes"])


# --- MLP embedding (G5): the sub-DAG is shipped as a flat node list, the same way the
# --- main energy DAG is.  The CUDA side is a generic interpreter over these nodes.
NODE_FMT = "<7i i 3q 8q"   # op,out,n_in,in[4],pad | tensor,rows,cols | in_rows[4],in_cols[4]


def _sym_val(x, counts, n):
    return {"n": n, "nall": n, "nf": 1, **{"nt%d" % t: counts[t]
                                           for t in range(len(counts))}}         .get(x, None)


def build_mlp(ir, atype_counts, n_atoms):
    """Parameter block for the uncompressed edge-embedding descriptor (指导_v3 §8 G5)."""
    g = ir["geometry"]
    nt = int(g["type_count"])
    sel = [int(s) for s in g["sel"]]
    n_slots = int(g["n_slots"])
    M = int(g["n_channels"])
    axis = int(g["axis_neuron"])
    n_dim = int(g["n_dim"])
    groups = ir["embedding"]["groups"]
    avg_t = g["normalization"]["avg_tensor"]
    std_t = g["normalization"]["std_tensor"]

    nodes, node_off, bufs = [], [], []
    meta = []
    for gr in groups:
        sd = gr["subdag"]
        first = len(nodes)
        bufs_before = len(bufs)
        # buffers of this group, sized by the widest row count it uses
        m = atype_counts[int(gr["center_type"])] * sel[int(gr["neighbor_type"])]
        local = {}
        for nd in sd["nodes"]:
            op = nd["op"]
            if op == "Input":
                # the input buffer is per group, not a global slot 0
                local[nd["id"]] = (len(bufs), m, 1)
                bufs.append(m)
            elif op == "Linear":
                w = list(ir["tensors"][nd["attrs"]["tensor"]]["shape"])
                in_cols = local[nd["inputs"][0]][2]
                out_cols = int(w[1] if not nd["attrs"].get("transpose_w") else w[0])
                local[nd["id"]] = (len(bufs), m, out_cols)
                bufs.append(m * out_cols)
            elif op == "Bias":
                in_cols = local[nd["inputs"][0]][2]
                local[nd["id"]] = (len(bufs), m, in_cols)
                bufs.append(m * in_cols)
            elif op in ("Tanh", "Sigmoid", "SiLU"):
                in_cols = local[nd["inputs"][0]][2]
                local[nd["id"]] = (len(bufs), m, in_cols)
                bufs.append(m * in_cols)
            elif op == "Concat":
                cols = sum(local[i][2] for i in nd["inputs"])
                local[nd["id"]] = (len(bufs), m, cols)
                bufs.append(m * cols)
            elif op == "Add":
                cols = local[nd["inputs"][0]][2]
                local[nd["id"]] = (len(bufs), m, cols)
                bufs.append(m * cols)
            else:
                raise ValueError("mlp embedding: unsupported op %s" % op)
        for nd in sd["nodes"]:
            op = nd["op"]
            if op == "Input":
                continue
            ins = [local[i][0] for i in nd["inputs"]]
            ins = ins + [0] * (4 - len(ins))
            irc = [local[i] for i in nd["inputs"]]
            irc = irc + [(0, 0, 0)] * (4 - len(irc))
            tid = int(nd["attrs"]["tensor"]) if "tensor" in nd["attrs"] else -1
            outb, rows, cols = local[nd["id"]]
            nodes.append(struct.pack(
                NODE_FMT, {"Linear": 2, "Bias": 3, "Add": 4, "Tanh": 8,
                           "Sigmoid": 9, "SiLU": 10, "Concat": 12}[op],
                outb, len(nd["inputs"]), *ins, 0, tid, rows, cols,
                *[x[1] for x in irc], *[x[2] for x in irc]))
        node_off.append((first, len(nodes) - first))
        # per-group buffer COUNT (the global indices in `local` stay global)
        meta.append((int(gr["center_type"]), int(gr["neighbor_type"]),
                     len(bufs) - bufs_before, local[sd["outputs"]["y"]][0], m))

    # the header's spare int carries the node count per group, so the reader does not
    # have to guess it from the remaining file length
    hdr = struct.pack("<II 8i 3d", MAGIC, VERSION, nt, n_slots, n_dim, M, axis,
                      len(groups), KIND_MLP, len(nodes) // len(groups),
                      float(g["cutoff"]),
                      float(g["cutoff_smoothing"]),
                      float(g["normalization"]["divisor"]))
    out = bytearray(hdr)
    out += struct.pack("<%di" % nt, *sel)
    out += struct.pack("<%di" % len(groups), *[x[0] for x in meta])
    out += struct.pack("<%di" % len(groups), *[x[1] for x in meta])
    out += struct.pack("<%di" % len(groups), *[x[2] for x in meta])
    out += struct.pack("<%di" % len(groups), *[x[3] for x in meta])
    out += struct.pack("<%dq" % len(groups), *[x[4] for x in meta])
    out += struct.pack("<2q", _off_of(ir, avg_t), _off_of(ir, std_t))
    out += struct.pack("<%dq" % len(bufs), *bufs)
    out += b"".join(nodes)
    # byte offset / length of each node's weight tensor in tensors.bin (0 = none)
    offs, byts = [], []
    for gr in groups:
        for nd in gr["subdag"]["nodes"]:
            if nd["op"] == "Input":
                continue
            if "tensor" in nd["attrs"]:
                t = ir["tensors"][nd["attrs"]["tensor"]]
                offs.append(int(t["offset"]))
                byts.append(int(t["nbytes"]))
            else:
                offs.append(0)
                byts.append(0)
    out += struct.pack("<%dq" % len(offs), *offs)
    out += struct.pack("<%dq" % len(byts), *byts)
    return bytes(out)


def build(ir, atype_counts=None, n_atoms=0):
    """-> bytes.  Raises on anything the kernels cannot represent."""
    if ir["embedding"]["kind"] == "mlp":
        if atype_counts is None:
            raise ValueError("the mlp embedding needs the per-type atom counts")
        return build_mlp(ir, atype_counts, n_atoms)
    if ir["embedding"]["kind"] != "tabulated":
        raise ValueError("unsupported embedding kind %r" % ir["embedding"]["kind"])
    g = ir["geometry"]
    nt = int(g["type_count"])
    sel = [int(s) for s in g["sel"]]
    n_slots = int(g["n_slots"])
    M = int(g["n_channels"])
    axis = int(g["axis_neuron"])
    n_dim = int(g["n_dim"])
    tabs = ir["embedding"]["tables"]
    n_tab = len(tabs)
    avg_t = g["normalization"]["avg_tensor"]
    std_t = g["normalization"]["std_tensor"]

    hdr = struct.pack("<II 8i 3d", MAGIC, VERSION, nt, n_slots, n_dim, M, axis,
                      n_tab, KIND_TABULATED, 0, float(g["cutoff"]),
                      float(g["cutoff_smoothing"]),
                      float(g["normalization"]["divisor"]))
    out = bytearray(hdr)
    out += struct.pack("<%di" % nt, *sel)
    ct = [int(t["center_type"]) for t in tabs]
    nb = [int(t["neighbor_type"]) for t in tabs]
    ns = [int(t["n_segments"]) for t in tabs]
    ch = [int(t["channels"]) for t in tabs]
    out += struct.pack("<%di" % n_tab, *ct)
    out += struct.pack("<%di" % n_tab, *nb)
    out += struct.pack("<%di" % n_tab, *ns)
    out += struct.pack("<%di" % n_tab, *ch)
    ti = []
    for t in tabs:
        info = [float(x) for x in t["table_info"]]
        if len(info) != 6:
            raise ValueError("table_info must have 6 entries")
        ti.extend(info)
    out += struct.pack("<%dd" % (6 * n_tab), *ti)
    out += struct.pack("<%dq" % n_tab, *[_off_of(ir, t["tensor"]) for t in tabs])
    out += struct.pack("<2q", _off_of(ir, avg_t), _off_of(ir, std_t))
    out += struct.pack("<%dq" % n_tab, *[_bytes_of(ir, t["tensor"]) for t in tabs])
    return bytes(out)


def nlist_params(ir):
    """(rcut, rcut_smth, ntypes, sel) for the v1.4 neighbour-list library."""
    g = ir["geometry"]
    return (float(g["cutoff"]), float(g["cutoff_smoothing"]),
            int(g["type_count"]), [int(s) for s in g["sel"]])


def write(ir, path, atype_counts=None, n_atoms=0):
    b = build(ir, atype_counts, n_atoms)
    with open(path, "wb") as f:
        f.write(b)
    return len(b)
