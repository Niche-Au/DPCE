#!/usr/bin/env python
"""Serialise a plan into the flat little-endian blob the CUDA backend reads.

Layout (all little-endian; `i64` = signed 64-bit):

    header  u32 magic 'DPGN', u32 version
            i32 n_fwd, n_fwd_slots, n_vjp, n_vjp_slots, n_tensors, n_aux
            i32 seed_slot, vjp_out_slot, atom_energy_slot, energy_slot
            i32 desc_slot, type_slot, ntypes, n_atoms
            i64 fwd_arena, vjp_arena
    fwd slots    i64[n_fwd_slots]
    vjp slots    i64[n_vjp_slots]
    fwd nodes    Node[n_fwd]
    vjp nodes    Node[n_vjp]
    fwd shapes   Shape[n_fwd]
    vjp shapes   Shape[n_vjp]
    tensors      Tensor[n_tensors]
    aux          i64[n_aux]

    Node   i32 op, out, n_in, in[4];  i64 a[4];  i64 list_off, list_len
    Shape  i64 out_rows, out_cols, in_rows[4], in_cols[4]
    Tensor i64 offset, nbytes, shape[4]; i32 dtype, rank, pad
"""
import struct

import numpy as np

from .planner import OP, OP_NAMES, PlanExec

MAGIC = 0x4E475044          # "DPGN"
# Bumped to 2 with the contiguous-run encoding.  The backend refuses a plan whose
# version it does not know, which is the only thing standing between a stale plan file
# and a silently wrong answer: the new field's zero default used to read as a valid
# offset and sent the gather down the fast path with the wrong rows.
VERSION = 2
DTYPE = {"float64": 0, "float32": 1, "int32": 2, "int64": 3}
ROLE = {"descriptor": 0, "type": 1}
NODE_FMT = "<7i i 4q 2q"   # 7 int32 + 1 pad (C alignment) + 6 int64 = 80 B

# Must match the DPCE_EPI_* defines in src/generic/dpce_plan.h.
EPI_TANH, EPI_SIGMOID, EPI_SILU, EPI_RESIDUAL, EPI_SCALE = 1, 2, 4, 8, 16


def _contig_code(off):
    """Encode the contiguous-run offset so that 0 means "not contiguous".

    A plain -1 sentinel looks fine until a plan is read that predates the field: the
    slot is zero-initialised, zero passes `>= 0`, and the kernel happily copies rows
    [0, n) as if that were the offset.  That is not hypothetical -- it produced a
    silently wrong MD.  off+1 makes the zero default mean the safe thing.
    """
    return -1 if off < 0 else off + 1


def _epi_flags(a):
    f = 0
    if a.get("tanh"):
        f |= EPI_TANH
    if a.get("sigmoid"):
        f |= EPI_SIGMOID
    if a.get("silu"):
        f |= EPI_SILU
    if a.get("residual"):
        f |= EPI_RESIDUAL
    if a.get("scale"):
        f |= EPI_SCALE
    return f
SHAPE_FMT = "<10q"
TENSOR_FMT = "<6q 4i"       # 6 int64 + 4 int32 = 64 B


def _mknode(op, out, ins, a, list_off=0, list_len=0):
    ins = list(ins)
    n_in = len(ins)
    ins = ins + [0] * (4 - len(ins))
    a = list(a) + [0] * (4 - len(a))
    return struct.pack(NODE_FMT, op, out, n_in, *ins[:4], 0, *a[:4], list_off,
                       list_len)


def _shape(out_rc, in_rcs):
    """The C side has no "1-D" marker: cols == 0 means a column vector there, so
    every dimension written to the plan is at least 1."""
    r = [out_rc[0], max(1, out_rc[1])] + [0] * 8
    for i, rc in enumerate(in_rcs[:4]):
        r[2 + i] = rc[0]
        r[6 + i] = max(1, rc[1])
    return struct.pack(SHAPE_FMT, *r)


class PlanWriter:
    def __init__(self, pl, T, tensor_records):
        self.pl = pl
        self.T = T
        self.recs = tensor_records
        self.aux = []

    def _aux(self, vals):
        off = len(self.aux)
        self.aux.extend(int(v) for v in vals)
        return off, len(vals)

    # ------------------------------------------------------------ nodes
    def _fwd(self):
        pl = self.pl
        out, shapes = [], []
        for nd in pl.nodes_phys:
            op, a = nd["op"], nd["aux"]
            L = OP_NAMES[op]
            ins = nd["in"]
            rc_out = pl._rc_of_phys(nd)
            in_rcs = nd.get("in_rc") or [rc_out] * len(ins)
            aa, lo, ln = [0, 0, 0, 0], 0, 0
            if L == "NOP":
                aa[0] = ROLE[a["role"]]
            elif L == "CONST":
                aa[0] = a["tensor"]
            elif L == "LINEAR":
                aa[0] = a["tensor"]
                aa[1] = 1 if a["transpose_w"] else 0
                aa[2] = a.get("a_off", 0)
            elif L == "BIAS":
                aa[0] = a["tensor"]
            elif L in ("ADD", "MUL", "SUB", "DIV"):
                aa[0] = a["bc"]
            elif L == "SCALESHIFT":
                aa[0] = a["scale"] if a.get("scale") is not None else -1
                aa[1] = a["shift"] if a.get("shift") is not None else -1
            elif L == "CONCAT":
                lo, ln = self._aux(a["offsets"])
            elif L == "EPILOGUE":
                aa[0] = _epi_flags(a)
            elif L == "GATHER":
                aa[1] = _contig_code(a.get("contig_off", -1))
                lo, ln = self._aux(a["rows"])
            elif L == "GROUPED_LINEAR":
                aa[0], aa[1] = a["k"], a["n"]
                aa[2] = 1 if a["transpose_w"] else 0
                flat = []
                # interleaved, five per member: weight, input slot, output slot,
                # rows, row offset.  Appending the offsets in a second loop instead
                # puts them where the backend reads the next member's weight.
                for mm in a["members"]:
                    flat += [mm["w"], mm["in"], mm["out"], mm["m"],
                             mm.get("a_off", 0)]
                lo, ln = self._aux(flat)
            out.append(_mknode(op, nd["out"], ins, aa, lo, ln))
            shapes.append(_shape(rc_out, in_rcs))
        return out, shapes

    def _vjp(self):
        pl = self.pl
        out, shapes = [], []
        for nd in pl.vnodes_phys:
            op, a = nd["op"], nd["aux"]
            L = OP_NAMES[op]
            ins = nd["in"]
            rc_out = (a["rc"][0], a["rc"][1])
            in_rcs = a.get("in_rc") or [rc_out] * len(ins)
            aa, lo, ln = [0, 0, 0, 0], 0, 0
            if L == "LINEAR_BWD":
                aa[0] = a["tensor"]
                aa[1] = 1 if a["transpose_w"] else 0
                aa[2] = a.get("a_off", 0)
            elif L == "ADD_INTO":
                aa[2] = a.get("a_off", 0)   # destination row offset
            elif L in ("COPY", "NEG"):
                aa[0] = 1 if a.get("reduce") else 0
                aa[1] = 1 if a.get("neg") else 0
            elif L == "MUL_BWD_B":
                aa[0] = a["other"]
                aa[1] = 1 if a.get("inv") else 0
                aa[2] = 1 if a.get("reduce") else 0
                aa[3] = max(1, a["other_rc"][0])   # other's rows: 1 => row-broadcast
            elif L in ("TANH_BWD", "SIGMOID_BWD"):
                aa[0] = a["y"]
            elif L == "SILU_BWD":
                aa[0] = a["x"]
            elif L in ("SCATTER", "SCATTER_ADD"):
                aa[0] = a["n_rows"]
                aa[1] = _contig_code(a.get("contig_off", -1))
                lo, ln = self._aux(a["rows"])
            elif L == "CONCATSPLIT":
                aa[0] = a["offset"]
            elif L == "SCALESHIFT_BWD":
                aa[0] = a["scale"]
            elif L == "EPILOGUE_BWD":
                aa[0] = a["y"]          # forward slot holding z, for act'(z)
                aa[1] = _epi_flags(a)
                aa[2] = a.get("sc", -1)  # forward slot holding the scale, if any
            out.append(_mknode(op, nd["out"], ins, aa, lo, ln))
            shapes.append(_shape(rc_out, in_rcs))
        return out, shapes

    # ------------------------------------------------------------ write
    def write(self, path):
        pl = self.pl
        fwd_nodes, fwd_shapes = self._fwd()
        vjp_nodes, vjp_shapes = self._vjp()
        tens = []
        for t in self.recs:
            shp = list(t["shape"]) + [1] * (4 - len(t["shape"]))
            tens.append(struct.pack(TENSOR_FMT, t["offset"], t["nbytes"],
                                    *shp[:4], DTYPE[t["dtype"]], len(t["shape"]),
                                    0, 0))
        slots = [p["alloc"] for p in pl.slots]
        vslots = [p["alloc"] for p in pl.vslots_phys]
        hdr = struct.pack(
            "<II 6i 4i 4i 2q", MAGIC, VERSION, len(fwd_nodes), len(slots),
            len(vjp_nodes), len(vslots), len(tens), len(self.aux),
            pl.vslot_map[pl.seed_lslot], pl.vslot_map[pl.vjp_out_lslot],
            pl.slot_map[pl.plan_of[pl.ir["dag"]["outputs"]["atom_energy"]]],
            pl.slot_map[pl.plan_of[pl.ir["dag"]["outputs"]["energy"]]],
            pl.slot_map[pl.plan_of[pl.ir["dag"]["inputs"]["descriptor"]]],
            pl.slot_map[pl.plan_of[pl.ir["dag"]["inputs"]["type"]]],
            pl.ntypes, pl.n,
            pl.arena_floats, pl.vjp_peak)
        blob = bytearray(hdr)
        blob += struct.pack("<%dq" % len(slots), *slots)
        blob += struct.pack("<%dq" % len(vslots), *vslots)
        blob += b"".join(fwd_nodes) + b"".join(vjp_nodes)
        blob += b"".join(fwd_shapes) + b"".join(vjp_shapes)
        blob += b"".join(tens)
        blob += struct.pack("<%dq" % len(self.aux), *self.aux) if self.aux else b""
        with open(path, "wb") as f:
            f.write(bytes(blob))
        return len(blob)
