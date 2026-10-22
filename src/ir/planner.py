#!/usr/bin/env python
"""IR v2 -> execution plan (指导_v3 §4).

The planner decides the compile-time / run-time split of 指导_v3 §4.2.  It takes a
validated IR plus the per-context dynamic quantities (atom counts and the atom-type
layout) and produces a flat, versioned plan:

  * every tensor gets a concrete shape, so buffer sizes are known up front;
  * a liveness pass maps logical tensors onto *physical* buffers and reuses them,
    so the footprint is the peak overlap rather than the sum of every tensor;
  * same-shape `Linear` nodes over the per-type blocks merge into one grouped
    dispatch, so `ntypes` different weights do not become `ntypes` tiny GEMMs;
  * the VJP is generated automatically from the forward DAG -- no hand-written
    backward exists for any particular network;
  * every unsupported shape/broadcast combination is a hard error, never a silent
    approximation.

Buffer convention: every tensor is 2-D `(rows, cols)` with `cols >= 1`.  A 1-D
tensor `[r]` is `(r, 1)` and a scalar is `(1, 1)`.  This is the IR's canonical
layout (`nframes` folded away, type blocks on the atom axis) and it makes the
elementwise / row-broadcast rules uniform.

`PlanExec` runs a plan on the host: it validates the plan before any CUDA exists
and doubles as the oracle for the GPU backend.
"""
import os

import numpy as np

from .schema import IRError, bind_shape

PLAN_VERSION = "dpce-plan/1.1"

# ---- op codes (kept in sync with src/generic/dpce_plan.h) -------------------
OP_NAMES = [
    # forward
    "NOP", "CONST", "LINEAR", "BIAS", "ADD", "MUL", "SUB", "DIV",
    "TANH", "SIGMOID", "SILU", "SCALESHIFT", "CONCAT", "GATHER", "MASK",
    "SUM", "GROUPED_LINEAR",
    "EPILOGUE",
    # backward
    "COPY", "NEG", "ADD_INTO", "REDUCE_ROWS", "BROADCAST", "LINEAR_BWD",
    "MUL_BWD_B", "TANH_BWD", "SIGMOID_BWD", "SILU_BWD", "SCATTER",
    "CONCATSPLIT", "MASK_BWD", "SCALESHIFT_BWD", "SUM_BWD",
    "EPILOGUE_BWD", "SCATTER_ADD",
]
OP = {name: i for i, name in enumerate(OP_NAMES)}

BC_NONE, BC_ROW = 0, 1


def _n(rows, cols):
    return int(rows) * max(1, int(cols))


def _bc(x, y):
    """Row-broadcast rule: identical shapes, or one operand is a single row."""
    if x == y:
        return x
    if x[1] == y[1] and y[0] == 1:
        return x
    if x[1] == y[1] and x[0] == 1:
        return y
    return None


def _fit(length, other):
    """Interpret a 1-D tensor of `length` against a 2-D `other`.

    A 1-D tensor is ambiguous on its own: `[240]` is a *row* when it multiplies an
    `[864,240]` activation (a per-feature bias) and a *column* when it is a per-atom
    quantity.  The consumer decides, and the decision is recorded in the plan
    (`in_rc`) so the kernels never have to guess.
    """
    if other[1] == length:
        return (1, length)
    if other[0] == length:
        return (length, 1)
    if length == 1:
        return (1, 1)
    return None


def _canon_dims(dims):
    """Drop the leading single-frame axis (nf == 1) from a reshape target."""
    d = list(dims)
    while len(d) > 1 and d[0] == 1:
        d.pop(0)
    return d


class Planner:
    def __init__(self, ir, atype, reuse=True, fuse=True):
        self.reuse = reuse
        self.fuse = fuse
        self.ir = ir
        self.nodes = {n["id"]: n for n in ir["dag"]["nodes"]}
        self.order = [n["id"] for n in ir["dag"]["nodes"]]
        self.atype = np.asarray(atype, dtype=np.int64)
        self.n = int(self.atype.shape[0])
        self.ntypes = int(ir["model"]["ntypes"])
        self.counts = [int((self.atype == t).sum()) for t in range(self.ntypes)]
        self.shp = {}
        self.plan_of = {}
        self.lnodes = []
        self.lslots = []
        self.is_const = set()

    # ------------------------------------------------------------- shapes
    def _resolve(self, node_id):
        n = self.nodes[node_id]
        op = n["op"]
        ins = [self.shp[i] for i in n["inputs"]]
        a = n["attrs"]
        if op == "Input":
            return (self.n, int(self.ir["geometry"]["descriptor_dim"])) \
                if a["name"] == "descriptor" else (self.n, 1)
        if op == "Const":
            shp = list(self.ir["tensors"][a["tensor"]]["shape"])
            tot = int(np.prod(shp)) if shp else 1
            if len(shp) <= 1:
                return (tot, 0)
            return (int(shp[0]), int(tot // int(shp[0])))
        if op == "Reshape":
            sym = {"n": self.n, "nall": self.n, "nf": 1}
            for t in range(16):
                sym["nt%d" % t] = self.counts[t] if t < self.ntypes else 0
            d = _canon_dims(bind_shape(a["shape"], sym))
            if int(np.prod(d)) != _n(*ins[0]):
                raise IRError("planner: reshape %s -> %s changes element count"
                              % (ins[0], d))
            return (int(d[0]), int(np.prod(d[1:])) if len(d) > 1 else 0)
        if op == "GatherByType":
            return (self.counts[a["type"]], ins[0][1])
        if op == "Linear":
            # forward is x @ W with W stored (k, n); transpose_w stores it (n, k)
            w = list(self.ir["tensors"][a["tensor"]]["shape"])
            # a_rows is set when the input is a row block of a bigger tensor (the
            # contiguous gather this Linear absorbed); the output has the block's row
            # count, not the parent's.
            rows = int(a.get("a_rows", ins[0][0]))
            return (rows, int(w[1] if not a.get("transpose_w") else w[0]))
        if op in ("Bias", "Tanh", "Sigmoid", "SiLU", "MaskByValidType",
                  "ScaleShift"):
            return ins[0]
        if op in ("Add", "Mul", "Sub", "Div"):
            s0, s1 = self._in_rc(node_id)
            r = _bc(s0, s1)
            if r is None:
                raise IRError("planner: unsupported broadcast %s %s at node %s"
                              % (s0, s1, node_id))
            return r
        if op == "Concat":
            if int(a.get("axis", 0)) != 0:
                raise IRError("planner: Concat axis %s is not the atom axis"
                              % a.get("axis"))
            return (int(sum(s[0] for s in ins)), ins[0][1])
        if op == "SumAtomicEnergy":
            return (1, 0)
        if op == "FusedEpilogue":
            # out = (prev) + scale * act(gemm + bias).  The gemm output and the
            # residual have the same shape by construction; the bias and scale are
            # per-column constants, which is how the kernel reads them.
            return tuple(ins[0])
        raise IRError("planner: op %s not lowerable to a plan" % op)

    def _in_rc(self, node_id):
        """How this node reads each of its inputs, as concrete (rows, cols)."""
        n = self.nodes[node_id]
        ins = [self.shp[i] for i in n["inputs"]]
        if n["op"] in ("Add", "Mul", "Sub", "Div"):
            s0, s1 = list(ins[0]), list(ins[1])
            if s0[1] == 0 and s1[1] == 0:
                if s0[0] != s1[0] and 1 not in (s0[0], s1[0]):
                    raise IRError("planner: 1-D lengths %d and %d do not match at "
                                  "node %s" % (s0[0], s1[0], node_id))
                return [(max(s0[0], s1[0]), 0)] * 2
            if s0[1] == 0 and s1[1] > 0:
                f = _fit(s0[0], s1)
                if f is None:
                    raise IRError("planner: 1-D operand %d does not fit %s at node %s"
                                  % (s0[0], tuple(s1), node_id))
                s0 = list(f)
            if s1[1] == 0 and s0[1] > 0:
                f = _fit(s1[0], s0)
                if f is None:
                    raise IRError("planner: 1-D operand %d does not fit %s at node %s"
                                  % (s1[0], tuple(s0), node_id))
                s1 = list(f)
            return [tuple(s0), tuple(s1)]
        if n["op"] == "Linear" and n["attrs"].get("a_rows"):
            # the input is a row block: read it as (a_rows, cols) starting at a_off
            return [(int(n["attrs"]["a_rows"]), int(ins[0][1]))] +                 [tuple(s) for s in ins[1:]]
        if n["op"] == "FusedEpilogue":
            # The gemm output and the residual are read whole; the bias and the scale
            # are per-column, which is how the kernel indexes them (bias[c], not
            # bias[i]).  Getting this wrong is silent: a per-column constant read as a
            # column vector still produces a number, just not the right one.
            a = n["attrs"]
            rc = [tuple(ins[0]), _fit(ins[1][0], ins[0]) or (1, ins[1][0])]
            k = 2
            if a["residual"]:
                rc.append(tuple(ins[k]))
                k += 1
            if a["scale"]:
                rc.append(_fit(ins[k][0], ins[0]) or (1, ins[k][0]))
            return rc
        return [tuple(s) for s in ins]

    # -------------------------------------------------------------- build
    # --------------------------------------------------------------- fusion
    def _fuse_epilogues(self):
        """Fold a fitting block's tail into one node.

        Every DeePMD fitting block ends in the same shape:

            z = W x + b            (Linear)
            out = prev + c * act(z)   (Add, act, Mul, Add)

        Run as separate nodes that is four kernels, each reading and writing the whole
        activation tensor, so a 240-wide row crosses memory four times per layer and
        four launches are spent on work a single pass could do.  This is exactly where
        the generic interpreter loses to a hand-written engine, and it is what the
        guide's "common fast path template" is for.

        The rewrite happens on the planner's own copy of the DAG, *before* either the
        forward lowering or the VJP planner reads it, so the backward is generated from
        the fused form and the two cannot drift apart.  It is a peephole pass over the
        planner's working graph -- the IR package on disk is untouched, and the
        structural-identity property G2 established still holds.

        Conservative on purpose: a node is only absorbed when it has exactly one
        consumer and the operand it absorbs is a Const, so nothing another branch reads
        can disappear.
        """
        nodes, order = self.nodes, self.order
        cons = {}
        for n in nodes.values():
            for i in n["inputs"]:
                cons.setdefault(i, []).append(n["id"])

        def one_use(t):
            return len(cons.get(t, [])) == 1

        def is_const(t):
            n = nodes.get(t)
            return n is not None and n["op"] == "Const"

        replaced, new_nodes, last_of = {}, {}, {}
        for nid in order:
            n = nodes.get(nid)
            if n is None or n["op"] != "Linear" or not one_use(nid):
                continue
            b = nodes.get(cons[nid][0])
            if b is None or b["op"] != "Add" or len(b["inputs"]) != 2:
                continue
            k = 0 if b["inputs"][0] == nid else 1
            bias = b["inputs"][1 - k]
            if not is_const(bias):
                continue

            chain, cur = [b["id"]], b["id"]
            tanh = False
            scale = residual = None
            if one_use(cur):
                h = nodes.get(cons[cur][0])
                if h is not None and h["op"] == "Tanh":
                    tanh = True
                    cur = h["id"]
                    chain.append(cur)
                    if one_use(cur):
                        m = nodes.get(cons[cur][0])
                        if m is not None and m["op"] == "Mul" and len(m["inputs"]) == 2:
                            kk = 0 if m["inputs"][0] == cur else 1
                            sc = m["inputs"][1 - kk]
                            if is_const(sc) and one_use(m["id"]):
                                a = nodes.get(cons[m["id"]][0])
                                if (a is not None and a["op"] == "Add"
                                        and len(a["inputs"]) == 2):
                                    k2 = 0 if a["inputs"][0] == m["id"] else 1
                                    pv = a["inputs"][1 - k2]
                                    if not is_const(pv):
                                        scale, residual = sc, pv
                                        cur = a["id"]
                                        chain += [m["id"], cur]
            if not (tanh or residual):
                continue          # a bare Add(bias) is already a single Bias node

            # The fused node takes over the id of the chain's last node, so anything
            # outside the chain that still names it -- the next layer's residual, for
            # one -- keeps resolving.  Inventing a fresh id instead leaves those
            # references dangling into nodes that no longer exist.
            fid = cur
            ins = [nid, bias]
            if residual is not None:
                ins.append(residual)
            if scale is not None:
                ins.append(scale)
            new_nodes[fid] = {
                "id": fid, "op": "FusedEpilogue", "inputs": ins,
                "attrs": {"tanh": tanh, "residual": residual is not None,
                          "scale": scale is not None}}
            for c in chain:
                replaced[c] = fid
                last_of[fid] = c

        if not new_nodes:
            return
        keep = []
        for nid in order:
            if nid in replaced:
                if last_of[replaced[nid]] == nid:
                    keep.append(replaced[nid])
                continue
            keep.append(nid)
        for c in list(replaced):
            nodes.pop(c, None)
        for fid, nd in new_nodes.items():
            nodes[fid] = nd          # after the pops: a fused id is also a chain id
        self.order = keep
        self.n_fused = len(new_nodes)

    def _elide_contiguous_gathers(self):
        """Drop a GatherByType that is only a row offset in disguise.

        When the atoms arrive grouped by type, a type's rows are one contiguous run, so
        `GatherByType` is a plain block copy -- and its single consumer is a Linear that
        then multiplies that very block.  The GEMM can read straight from the offset, so
        the copy is pure overhead.

        Removing the gather removes its adjoint too.  The VJP rule for GatherByType is a
        scatter back into the full atom axis; with the gather gone the Linear's input
        cotangent already lives there, so the scatter and its memset disappear as well.
        Between the two type branches the blocks cover every row, so nothing is left
        needing a zero fill.

        Same rewrite style as the epilogue fusion: applied to the planner's own copy of
        the DAG before either lowering sees it, so forward and backward stay consistent
        by construction.  Conservative -- one consumer, a Linear, contiguous rows -- and
        it silently does nothing when any of that fails to hold.
        """
        nodes, order = self.nodes, self.order
        cons = {}
        for n in nodes.values():
            for i in n["inputs"]:
                cons.setdefault(i, []).append(n["id"])

        drop, retarget = set(), {}
        for nid in order:
            g = nodes.get(nid)
            if g is None or g["op"] != "GatherByType":
                continue
            rows = np.where(self.atype == g["attrs"]["type"])[0]
            if len(rows) < 2 or not np.all(np.diff(rows) == 1):
                continue                      # not contiguous: the copy is real work
            users = cons.get(nid, [])
            if len(users) != 1:
                continue                      # more than one consumer: keep the copy
            u = nodes.get(users[0])
            if u is None or u["op"] != "Linear" or u["inputs"][0] != nid:
                continue
            retarget[u["id"]] = (g["inputs"][0], int(rows[0]), len(rows))
            drop.add(nid)

        if not drop:
            return
        for nid in drop:
            nodes.pop(nid, None)
        for nid, (src, off, nrows) in retarget.items():
            u = nodes[nid]
            u["inputs"] = [src] + list(u["inputs"][1:])
            u["attrs"] = dict(u["attrs"], a_off=off, a_rows=nrows)
        self.order = [nid for nid in order if nid not in drop]
        self.n_elided = len(drop)

    def choose_backend(self):
        """指导_v3 §8 G4: the planner picks the fast path or the generic one.

        Imported lazily: fastpath imports IRError from here, so a module-level import
        would be circular.
        """
        from .fastpath import select_backend
        self.backend, self.backend_reasons = select_backend(self.ir)
        return self.backend

    def build(self):
        self.choose_backend()
        if getattr(self, "fuse", True) and os.environ.get("DPCE_NO_EPIFUSE") is None:
            self._fuse_epilogues()
            self._elide_contiguous_gathers()
        for nid in self.order:
            self.shp[nid] = self._resolve(nid)
            if self.nodes[nid]["op"] == "Const":
                self.is_const.add(nid)
        self.in_rc = {nid: self._in_rc(nid) for nid in self.order}
        for pos, nid in enumerate(self.order):
            n = self.nodes[nid]
            op, a = n["op"], n["attrs"]
            r, c = self.shp[nid]
            if op == "Reshape":
                self.plan_of[nid] = self.plan_of[n["inputs"][0]]
                continue
            ins = [self.plan_of[i] for i in n["inputs"]]
            sid = len(self.lslots)
            self.lslots.append({"rows": r, "cols": c, "n": _n(r, c)})
            self.plan_of[nid] = sid
            self.lnodes.append(dict(self._lower(n, ins, sid), _pos=pos))
        self._depth_schedule()
        self._group_linears()
        # The backward pass runs after the whole forward, so every forward buffer it
        # reads must survive the forward.  Build the (logical) VJP first, collect
        # those buffers, then do the physical assignment with them pinned.
        self._plan_vjp()
        self._assign(self._pinned_slots())
        self._assign_vjp()
        return self

    def _pinned_slots(self):
        """Logical forward slots the VJP reads from the forward buffers."""
        pinned = set()
        for nd in self.vnodes:
            for k in ("y", "x", "other", "sc"):
                v = nd["aux"].get(k)
                if isinstance(v, int):
                    pinned.add(v)
        # Constants are re-copied into their arena slot by a CONST node on every pass.
        # Pinning those slots lets the backend preload them once at load time instead,
        # which removes 12 launches and 12 device-to-device copies per call.  They are
        # biases and per-channel scales -- a few hundred doubles each -- so never
        # reusing their buffers costs nothing.
        for nid in self.is_const:
            if nid in self.plan_of:
                pinned.add(self.plan_of[nid])
        # Model inputs are rewritten at the start of every call, so their buffers must
        # belong to them alone.  Pinning stops the allocator from *freeing* a slot; it
        # does not stop it from handing the same physical buffer to a second slot once
        # the first is dead -- and a constant that was preloaded once at load time then
        # sits in a buffer the next call's descriptor upload overwrites.  That is not
        # hypothetical: the bias vector landed in the descriptor's buffer and the whole
        # fitting net read a clobbered bias.
        for key in ("descriptor", "type"):
            nid = self.ir["dag"]["inputs"].get(key)
            if nid is not None and nid in self.plan_of:
                pinned.add(self.plan_of[nid])
        return pinned

    def _lower(self, n, ins, sid):
        op, a = n["op"], n["attrs"]
        base = {"in": list(ins), "out": sid, "ir": n["id"], "aux": {},
                "in_rc": [list(x) for x in self.in_rc[n["id"]]]}
        if op == "Input":
            return dict(base, op=OP["NOP"], aux={"role": a["name"]})
        if op == "Const":
            return dict(base, op=OP["CONST"], aux={"tensor": a["tensor"]})
        if op == "GatherByType":
            rows = np.where(self.atype == a["type"])[0].astype(np.int32)
            # When the atoms arrive grouped by type -- which is what every real caller
            # does -- a type's rows are one contiguous run, and the gather is a plain
            # copy rather than a strided row gather.  Recorded so the kernel can take
            # the cheap path.
            contig = int(rows[0]) if (len(rows) > 1
                                      and np.all(np.diff(rows) == 1)) else -1
            return dict(base, op=OP["GATHER"],
                        aux={"rows": rows.tolist(), "contig_off": contig})
        if op == "Linear":
            return dict(base, op=OP["LINEAR"],
                        aux={"tensor": a["tensor"],
                             "transpose_w": bool(a.get("transpose_w")),
                             "transpose_x": bool(a.get("transpose_x")),
                             "a_off": int(a.get("a_off", 0))})
        if op == "FusedEpilogue":
            return dict(base, op=OP["EPILOGUE"],
                        aux={"tanh": bool(a["tanh"]),
                             "residual": bool(a["residual"]),
                             "scale": bool(a["scale"])})
        if op == "Bias":
            return dict(base, op=OP["BIAS"], aux={"tensor": a["tensor"]})
        if op in ("Add", "Mul", "Sub", "Div"):
            bc = BC_NONE if self.shp[n["inputs"][0]] == self.shp[n["inputs"][1]] \
                else BC_ROW
            return dict(base, op=OP[op.upper()], aux={"bc": bc})
        if op == "Tanh":
            return dict(base, op=OP["TANH"])
        if op == "Sigmoid":
            return dict(base, op=OP["SIGMOID"])
        if op == "SiLU":
            return dict(base, op=OP["SILU"])
        if op == "ScaleShift":
            return dict(base, op=OP["SCALESHIFT"],
                        aux={"scale": a.get("scale"), "shift": a.get("shift")})
        if op == "Concat":
            offs, acc = [], 0
            for i in n["inputs"]:
                offs.append(acc)
                acc += self.shp[i][0]
            return dict(base, op=OP["CONCAT"],
                        aux={"offsets": offs,
                             "rows": [self.shp[i][0] for i in n["inputs"]]})
        if op == "MaskByValidType":
            return dict(base, op=OP["MASK"])
        if op == "SumAtomicEnergy":
            return dict(base, op=OP["SUM"])
        raise IRError("planner: op %s not lowerable" % op)

    def _depth_schedule(self):
        """Order the schedule by DAG depth (longest path from the inputs).

        The frozen graphs interleave the per-type chains node by node, which makes
        same-shape work non-adjacent and defeats batched dispatch.  Depth ordering
        puts the i-th node of every independent chain side by side, which is exactly
        the layout grouped type dispatch needs (指导_v3 §4.3).
        """
        prod = {}
        for k, nd in enumerate(self.lnodes):
            if nd["out"] is not None:
                prod[nd["out"]] = k
        depth = []
        for k, nd in enumerate(self.lnodes):
            d = 0
            for src in nd["in"]:
                q = prod.get(src)
                if q is not None and q < k:
                    d = max(d, depth[q] + 1)
            depth.append(d)
        idx = sorted(range(len(self.lnodes)),
                     key=lambda k: (depth[k], self.lnodes[k].get("_pos", 0)))
        self.lnodes = [self.lnodes[k] for k in idx]
        for pos, nd in enumerate(self.lnodes):
            nd["_pos"] = pos

    # ------------------------------------------- grouped type dispatch
    def _group_linears(self):
        """Merge same-shape Linear nodes into one grouped dispatch (指导_v3 §4.3).

        The per-type fitting blocks share (k, n) and differ only in weights and in the
        number of atoms they cover; issuing one GEMM per type does not scale to many
        elements.  A group becomes a single GROUPED_LINEAR node carrying one entry
        per member (weight tensor, input slot, output slot, row count).
        """
        # backward reachability over the plan, so grouping can respect dependencies
        prod = {}
        for k, nd in enumerate(self.lnodes):
            if nd["out"] is not None:
                prod[nd["out"]] = k
        # earliest consumer position of each logical slot, and producer positions:
        # a grouped node must sit strictly between the two
        cons, ppos = {}, {}
        for nd in self.lnodes:
            pos = nd.get("_pos", 0)
            if nd["out"] is not None:
                ppos[nd["out"]] = pos
            for src in nd["in"]:
                cons[src] = min(cons.get(src, 10 ** 9), pos)

        back = {}
        for k, nd in enumerate(self.lnodes):
            acc = {k}
            for src in nd["in"]:
                q = prod.get(src)
                if q is not None and q < k:
                    acc |= back[q]
            back[k] = acc

        groups = {}
        for k, nd in enumerate(self.lnodes):
            if nd["op"] != OP["LINEAR"]:
                continue
            key = (self.lslots[nd["in"][0]]["cols"], self.lslots[nd["out"]]["cols"],
                   nd["aux"]["transpose_w"], nd["aux"]["transpose_x"])
            groups.setdefault(key, []).append(k)
        self.grouped = []
        merged = set()
        for key, idxs in sorted(groups.items()):
            if len(idxs) < 2:
                continue
            k_cols, n_cols, tw, tx = key
            idx_set = set(idxs)
            deps = {j: (back[j] & idx_set) - {j} for j in idxs}
            # Split into levels: a member may not sit in the same batch as another
            # member it depends on (directly or through the DAG), or the batch would
            # read a buffer it has not written yet.  Members in the same level are
            # mutually independent, which is exactly what a batched dispatch needs.
            levels = {}
            for j in idxs:
                lvl = 0
                for m in deps[j]:
                    lvl = max(lvl, levels[m] + 1)
                levels[j] = lvl
            batches = {}
            for j in idxs:
                batches.setdefault(levels[j], []).append(j)
            for _, batch in sorted(batches.items()):
                if len(batch) < 2:
                    continue
                members = [{"w": self.lnodes[j]["aux"]["tensor"],
                            "in": self.lnodes[j]["in"][0],
                            "out": self.lnodes[j]["out"],
                            # the member's row count is its OUTPUT's, not its input's:
                            # when the input is a row block of a bigger tensor (the
                            # elided gather) the input slot spans the whole atom axis.
                            "m": self.lslots[self.lnodes[j]["out"]]["rows"],
                            "a_off": int(self.lnodes[j]["aux"].get("a_off", 0))}
                           for j in batch]
                lo = 0
                for j in batch:
                    for src in self.lnodes[j]["in"]:
                        lo = max(lo, ppos.get(src, -1) + 1)
                hi = min(cons.get(self.lnodes[j]["out"], 10 ** 9) for j in batch)
                if lo >= hi:
                    # no single schedule slot satisfies both "after every input" and
                    # "before every consumer" -- keep the members separate rather than
                    # silently reorder them
                    continue
                g = {"op": OP["GROUPED_LINEAR"], "in": [], "ir": None,
                     "aux": {"k": k_cols, "n": n_cols, "transpose_w": tw,
                             "transpose_x": tx, "members": members},
                     "out": members[0]["out"], "_pos": lo}
                for j in batch:
                    merged.add(j)
                self.grouped.append(g)
        self.lnodes = [nd for k, nd in enumerate(self.lnodes) if k not in merged]
        self.lnodes += [{"op": g["op"], "in": [], "out": g["out"],
                         "aux": g["aux"], "ir": None, "grouped": True,
                         "_pos": g["_pos"]} for g in self.grouped]
        # a grouped node replaces members scattered through the schedule; restore a
        # valid topological order (its position is the earliest member's)
        self.lnodes.sort(key=lambda nd: nd.get("_pos", 0))

    # ------------------------------------------------- liveness + reuse
    def _assign(self, pinned=()):
        """Map logical tensors onto physical buffers, reusing freed ones.

        The arena size is the *peak overlap*, not the sum of every tensor.  A logical
        tensor keeps its first physical assignment for the whole plan; only the
        physical buffer is released for reuse.
        """
        def slots_of(nd):
            ins = list(nd["in"])
            outs = [nd["out"]] if nd["out"] is not None else []
            if nd.get("grouped"):
                for mm in nd["aux"]["members"]:
                    ins.append(mm["in"])
                    outs.append(mm["out"])
            return ins, outs

        order = [nd for nd in self.lnodes if nd["op"] != OP["NOP"]]
        last = {}
        for k, nd in enumerate(order):
            ins, outs = slots_of(nd)
            for s in ins:
                last[s] = k
            for o in outs:
                last.setdefault(o, k)
        for nd in self.lnodes:
            if nd["op"] == OP["NOP"]:
                last.setdefault(nd["out"], -1)
        for s in pinned:
            last[s] = len(order)          # live through the backward pass

        phys, free, mapping = [], {}, {}

        def alloc(n):
            if self.reuse:
                cands = [s for s in free if free[s] and s >= n]
                if cands:
                    return free[min(cands)].pop()
            phys.append({"alloc": n})
            return len(phys) - 1

        for k, nd in enumerate(order):
            ins, outs = slots_of(nd)
            for s in ins:
                if s not in mapping:
                    mapping[s] = alloc(self.lslots[s]["n"])
            for o in outs:
                if o not in mapping:
                    mapping[o] = alloc(self.lslots[o]["n"])
            for s in list(mapping):
                if last.get(s, -1) == k and s not in outs:
                    free.setdefault(phys[mapping[s]]["alloc"], []).append(mapping[s])

        # model inputs that no node reads (the type vector is consumed implicitly by
        # ScaleShift/Mask) still need a home in the arena
        for nd in self.lnodes:
            ins, outs = slots_of(nd)
            for s in ins + outs:
                if s not in mapping:
                    mapping[s] = alloc(self.lslots[s]["n"])

        self.slot_map = mapping
        self.slots = phys
        self.arena_floats = sum(p["alloc"] for p in phys)
        self.naive_floats = sum(s["n"] for s in self.lslots)
        self.nodes_phys = []
        for nd in self.lnodes:
            e = {"op": nd["op"], "in": [mapping[s] for s in nd["in"]],
                 "out": mapping[nd["out"]] if nd["out"] is not None else -1,
                 "aux": nd["aux"], "ir": nd["ir"], "in_rc": nd.get("in_rc")}
            if nd.get("grouped"):
                e["aux"] = dict(nd["aux"],
                                members=[dict(mm, **{"in": mapping[mm["in"]],
                                                     "out": mapping[mm["out"]]})
                                         for mm in nd["aux"]["members"]])
            self.nodes_phys.append(e)

    # --------------------------------------------------------------- VJP
    def build_vjp(self):
        """Kept for callers that build the plan and the VJP in one go."""
        self._plan_vjp()
        self._assign_vjp()
        return self

    def _plan_vjp(self):
        bar, self.vnodes, self.vslots, written = {}, [], [], set()

        def vslot(rows, cols):
            sid = len(self.vslots)
            self.vslots.append({"rows": rows, "cols": cols, "n": _n(rows, cols)})
            return sid

        def bar_of(fslot):
            if fslot not in bar:
                s = self.lslots[fslot]
                bar[fslot] = vslot(s["rows"], s["cols"])
            return bar[fslot]

        def emit(op, ins, out, aux=None):
            aux = dict(aux or {})
            aux["rc"] = [self.vslots[out]["rows"], self.vslots[out]["cols"]]
            aux["in_rc"] = [[self.vslots[i]["rows"], self.vslots[i]["cols"]]
                             for i in ins]
            self.vnodes.append({"op": op, "in": list(ins), "out": out,
                                "aux": aux})

        def acc(target_fslot, opcode, src, aux=None, rows=None):
            sid = bar_of(target_fslot)
            if target_fslot not in written:
                emit(opcode, [src], sid, aux)
                written.add(target_fslot)
            else:
                s = self.lslots[target_fslot]
                # The temporary holds only the block, so the opcode that fills it must
                # NOT apply the parent's row offset -- and the accumulation that moves
                # it into the parent must.  Sizing the temporary like the parent instead
                # reads uninitialised rows past the block and adds them in.
                r = rows if rows is not None else s["rows"]
                tmp = vslot(r, s["cols"])
                a2 = dict(aux or {})
                if "a_off" in a2:
                    a2["a_off"] = 0
                emit(opcode, [src], tmp, a2)
                rc = [self.vslots[tmp]["rows"], self.vslots[tmp]["cols"]]
                self.vnodes.append({"op": OP["ADD_INTO"], "in": [tmp], "out": sid,
                                    "aux": {"a_off": (aux or {}).get("a_off", 0),
                                            "rc": rc, "in_rc": [list(rc)]}})

        e = self.ir["dag"]["outputs"]["energy"]
        seed = vslot(1, 1)
        self.seed_lslot = seed
        bar[self.plan_of[e]] = seed
        written.add(self.plan_of[e])

        for nid in reversed(self.order):
            n = self.nodes[nid]
            fslot = self.plan_of[nid]
            if n["op"] in ("Input", "Const", "Reshape") or fslot not in bar:
                continue
            self._bwd(n, fslot, bar[fslot], acc, emit, bar_of)

        desc = self.ir["dag"]["inputs"]["descriptor"]
        if self.plan_of[desc] not in bar:
            raise IRError("planner: the descriptor has no cotangent")
        self.vjp_out_lslot = bar[self.plan_of[desc]]
        self._fuse_scatter_add()
        return self

    def _fuse_scatter_add(self):
        """Merge a SCATTER immediately followed by its ADD_INTO into one node.

        `acc` emits that pair whenever a forward slot receives cotangents from more than
        one consumer: scatter into a fresh temporary, then add the temporary into the
        accumulator.  That is a memset of the whole tensor, a pass to write the
        scattered values, and then a read of both sides to combine them -- three passes
        over 2592x1600 doubles.  A single atomic scatter into the accumulator does it in
        one.  The pair is adjacent by construction (acc emits them back to back), so the
        match is exact rather than a heuristic.
        """
        out, i, merged = [], 0, 0
        while i < len(self.vnodes):
            a = self.vnodes[i]
            if a["op"] == OP["SCATTER"] and i + 1 < len(self.vnodes):
                b = self.vnodes[i + 1]
                if (b["op"] == OP["ADD_INTO"] and len(b["in"]) == 1
                        and b["in"][0] == a["out"]):
                    out.append({"op": OP["SCATTER_ADD"], "in": list(a["in"]),
                                "out": b["out"],
                                "aux": dict(a["aux"], rc=b["aux"]["rc"])})
                    merged += 1
                    i += 2
                    continue
            out.append(a)
            i += 1
        self.vnodes = out
        self.n_scatter_add = merged

    def _bwd(self, n, fslot, g, acc, emit, bar_of):
        # `emit` and `bar_of` are _plan_vjp's closures; the fused epilogue is the only
        # rule that needs more than `acc` gives it (two destinations, two sources).
        op, a = n["op"], n["attrs"]
        ins = n["inputs"]
        fin = [self.plan_of[i] for i in ins]
        live = [not (i in self.is_const) for i in ins]

        def both(fn):
            for k, t in enumerate(fin):
                if live[k]:
                    fn(k, t)

        if op == "Linear":
            if a.get("transpose_x"):
                raise IRError("planner: no VJP rule for transpose_x Linear")
            for k, t in enumerate(fin):
                if live[k]:
                    # a_off: the output cotangent is a row block of a bigger tensor (the
                    # full atom axis) and must land at that offset, not at row 0.
                    acc(t, OP["LINEAR_BWD"], g,
                        {"tensor": a["tensor"],
                         "transpose_w": bool(a.get("transpose_w")),
                         "transpose_x": bool(a.get("transpose_x")),
                         "a_off": int(a.get("a_off", 0))},
                        rows=int(a["a_rows"]) if a.get("a_rows") else None)
        elif op == "Bias":
            both(lambda k, t: acc(t, OP["COPY"], g, {"reduce": 0, "neg": 0}))
        elif op in ("Add", "Sub"):
            orc = self.shp[n["id"]][0]
            for k, t in enumerate(fin):
                if not live[k]:
                    continue
                neg = 1 if (op == "Sub" and k == 1) else 0
                red = 1 if self.in_rc[n["id"]][k][0] != orc else 0
                acc(t, OP["COPY"], g, {"reduce": red, "neg": neg})
        elif op == "Mul":
            irc = self.in_rc[n["id"]]
            orc = self.shp[n["id"]][0]
            for k, t in enumerate(fin):
                if not live[k]:
                    continue
                acc(t, OP["MUL_BWD_B"], g,
                    {"other": fin[1 - k], "inv": 0,
                     "reduce": 1 if irc[k][0] != orc else 0,
                     "other_rc": list(irc[1 - k])})
        elif op == "Div":
            if not live[0]:
                raise IRError("planner: no VJP rule for the denominator of Div")
            acc(fin[0], OP["MUL_BWD_B"], g,
                {"other": fin[1], "inv": 1, "reduce": 0,
                 "other_rc": list(self.in_rc[n["id"]][1])})
        elif op == "FusedEpilogue":
            # forward: out = (prev) + scale * act(z),  z = gemm + bias
            # The forward kernel leaves z in the gemm output slot -- safe, because the
            # fused node is that slot's only consumer -- and the backward reads it back
            # to rebuild act'(z).  Naming it in "y" is what gets that buffer pinned
            # through the forward by _pinned_slots.
            has_res = bool(a["residual"])
            has_scale = bool(a["scale"])
            if has_res:
                acc(fin[2], OP["COPY"], g, {"reduce": 0, "neg": 0})
            aux = {"y": fin[0], "tanh": bool(a["tanh"]), "scale": has_scale}
            if has_scale:
                # The scale is a Const: it has no cotangent, so it cannot be an input
                # slot of a VJP node.  It rides in aux as a *forward* slot and the
                # kernel reads its values straight out of the forward buffer, the same
                # way TANH_BWD reads its saved y.
                aux["sc"] = fin[2 + (1 if has_res else 0)]
            emit(OP["EPILOGUE_BWD"], [g], bar_of(fin[0]), aux)
        elif op == "Tanh":
            acc(fin[0], OP["TANH_BWD"], g, {"y": fslot})
        elif op == "Sigmoid":
            acc(fin[0], OP["SIGMOID_BWD"], g, {"y": fslot})
        elif op == "SiLU":
            acc(fin[0], OP["SILU_BWD"], g, {"x": fin[0]})
        elif op == "ScaleShift":
            if a.get("scale") is not None:
                acc(fin[0], OP["SCALESHIFT_BWD"], g, {"scale": a["scale"]})
            else:
                acc(fin[0], OP["COPY"], g, {"reduce": 0, "neg": 0})
        elif op == "Concat":
            off, offs = 0, []
            for i in ins:
                offs.append(off)
                off += self.shp[i][0]
            for k, t in enumerate(fin):
                if live[k]:
                    acc(t, OP["CONCATSPLIT"], g,
                        {"offset": offs[k], "rows": self.lslots[t]["rows"]})
        elif op == "GatherByType":
            rows = np.where(self.atype == a["type"])[0].astype(np.int32)
            contig = int(rows[0]) if (len(rows) > 1
                                      and np.all(np.diff(rows) == 1)) else -1
            acc(fin[0], OP["SCATTER"], g,
                {"rows": rows.tolist(), "n_rows": self.n, "contig_off": contig})
        elif op == "MaskByValidType":
            acc(fin[0], OP["MASK_BWD"], g)
        elif op == "SumAtomicEnergy":
            acc(fin[0], OP["SUM_BWD"], g)
        else:
            raise IRError("planner: no VJP rule for %s" % op)

    def _assign_vjp(self):
        if getattr(self, "vnodes_phys", None):
            return self
        order = self.vnodes
        last = {}
        for k, nd in enumerate(order):
            for s in nd["in"]:
                last[s] = k
            last.setdefault(nd["out"], k)
        phys, free, mapping = [], {}, {}

        def alloc(n):
            if self.reuse:
                cands = [s for s in free if free[s] and s >= n]
                if cands:
                    return free[min(cands)].pop()
            phys.append({"alloc": n})
            return len(phys) - 1

        for k, nd in enumerate(order):
            for s in nd["in"]:
                if s not in mapping:
                    mapping[s] = alloc(self.vslots[s]["n"])
            if nd["out"] not in mapping:
                mapping[nd["out"]] = alloc(self.vslots[nd["out"]]["n"])
            for s in list(mapping):
                if last.get(s, -1) == k and s != nd["out"]:
                    free.setdefault(phys[mapping[s]]["alloc"], []).append(
                        mapping.pop(s))
        for nd in order:
            for s in list(nd["in"]) + [nd["out"]]:
                if s not in mapping:
                    mapping[s] = alloc(self.vslots[s]["n"])
        self.vslot_map = mapping
        self.vslots_phys = phys
        self.vjp_peak = sum(p["alloc"] for p in phys)
        def fix(aux):
            a = dict(aux)
            for k in ("y", "x", "other", "sc"):
                if k in a and isinstance(a[k], int):
                    a[k] = self.slot_map[a[k]]
            return a

        self.vnodes_phys = [{"op": nd["op"], "in": [mapping[s] for s in nd["in"]],
                             "out": mapping[nd["out"]], "aux": fix(nd["aux"])}
                            for nd in order]

    def _rc_of_phys(self, nd):
        """(rows, cols) of a planned node's output, for the serialised shape table."""
        if nd["ir"] is not None:
            return self.shp[nd["ir"]]
        a = nd["aux"]
        if "members" in a:
            return (a["members"][0]["m"], a["n"])
        return (1, 1)

    # ------------------------------------------------------------ output
    def summary(self):
        from collections import Counter
        return {
            "plan_version": PLAN_VERSION,
            "n": self.n, "ntypes": self.ntypes, "counts": self.counts,
            "n_fwd_nodes": len(self.nodes_phys),
            "n_vjp_nodes": len(self.vnodes_phys),
            "n_grouped": len(getattr(self, "grouped", [])),
            "grouped_members": [len(g["aux"]["members"])
                                for g in getattr(self, "grouped", [])],
            "n_physical_buffers": len(self.slots),
            "arena_floats": self.arena_floats,
            "naive_floats": self.naive_floats,
            "arena_MiB": self.arena_floats * 8 / 1048576,
            "naive_MiB": self.naive_floats * 8 / 1048576,
            "vjp_peak_MiB": self.vjp_peak * 8 / 1048576,
            "fwd_ops": dict(Counter(OP_NAMES[nd["op"]] for nd in self.nodes_phys)),
            "vjp_ops": dict(Counter(OP_NAMES[nd["op"]] for nd in self.vnodes_phys)),
        }


# ==========================================================================
# host-side plan executor (oracle for the GPU backend)
# ==========================================================================
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class PlanExec:
    """Executes a plan on the host in float64.

    Buffers are flat float64 arrays; a logical tensor of shape (rows, cols) occupies
    the first rows*cols entries of its physical buffer (physical buffers can be
    larger than any single logical tensor, because slots are reused).
    """

    def __init__(self, pl, tensors):
        self.pl = pl
        self.T = tensors
        self.rc = {}
        for nd in pl.nodes_phys:
            self.rc[id(nd)] = (pl.shp[nd["ir"]] if nd["ir"] is not None
                               else (nd["aux"]["members"][0]["m"], nd["aux"]["n"]))
    def _rc(self, nd):
        return self.rc[id(nd)]

    def _put(self, b, nd, x):
        r, c = self._rc(nd)
        b[nd["out"]][:r * max(1, c)] =             np.asarray(x, dtype=np.float64).reshape(r, max(1, c)).ravel()

    def _in(self, b, nd, k):
        irc = nd.get("in_rc")
        r, c = (irc[k] if irc else self._rc(nd))
        return b[nd["in"][k]][:r * max(1, c)].reshape(r, max(1, c))

    def _t(self, tid):
        return np.asarray(self.T[tid], dtype=np.float64)

    # ------------------------------------------------------------ forward
    def forward(self, descriptor, atype):
        pl = self.pl
        at = np.asarray(atype, dtype=np.int64)
        b = [np.zeros(p["alloc"], dtype=np.float64) for p in pl.slots]
        for nd in pl.nodes_phys:
            a = nd["aux"]
            if nd["op"] == OP["NOP"] and "role" in a:
                v = (np.asarray(descriptor, dtype=np.float64)
                     if a["role"] == "descriptor" else at.astype(np.float64))
                b[nd["out"]][:v.size] = v.ravel()
        for nd in pl.nodes_phys:
            if nd["op"] != OP["NOP"]:
                self._fwd(nd, b, at)
        return b

    def _fwd(self, nd, b, at):
        op, a = nd["op"], nd["aux"]
        L = OP_NAMES[op]
        r, c = self._rc(nd)
        if L == "CONST":
            t = self._t(a["tensor"]).ravel()
            b[nd["out"]][:t.size] = t
            return
        if L == "GROUPED_LINEAR":
            k, n = a["k"], a["n"]
            for mm in a["members"]:
                W = self._t(mm["w"])
                if a["transpose_w"]:
                    W = W.T
                m = mm["m"]
                b[mm["out"]][:m * n] = (b[mm["in"]][:m * k].reshape(m, k) @ W).ravel()
            return
        if L == "GATHER":
            idx = np.asarray(a["rows"], dtype=np.int64)
            # the input's *logical* shape, not the physical buffer's: slots are
            # reused, so the buffer's current occupant may be a different tensor
            sc = max(1, nd["in_rc"][0][1])
            self._put(b, nd, b[nd["in"][0]].reshape(-1, sc)[idx])
            return
        if L == "LINEAR":
            W = self._t(a["tensor"])
            if a["transpose_w"]:
                W = W.T
            self._put(b, nd, self._in(b, nd, 0) @ W)
            return
        if L == "BIAS":
            self._put(b, nd, self._in(b, nd, 0) + self._t(a["tensor"])[None, :])
            return
        if L in ("ADD", "MUL", "SUB", "DIV"):
            x = self._in(b, nd, 0)
            y = self._in(b, nd, 1)
            self._put(b, nd, {"ADD": x + y, "MUL": x * y, "SUB": x - y,
                              "DIV": x / y}[L])
            return
        if L in ("TANH", "SIGMOID", "SILU"):
            x = self._in(b, nd, 0)
            if L == "TANH":
                self._put(b, nd, np.tanh(x))
            elif L == "SIGMOID":
                self._put(b, nd, _sigmoid(x))
            else:
                self._put(b, nd, x * _sigmoid(x))
            return
        if L == "SCALESHIFT":
            y = self._in(b, nd, 0).copy()
            if a.get("scale") is not None:
                y = y * self._t(a["scale"])[at][:, None]
            if a.get("shift") is not None:
                y = y + self._t(a["shift"])[at][:, None]
            self._put(b, nd, y)
            return
        if L == "CONCAT":
            cc = max(1, c)
            off = 0
            for k, nr in enumerate(a["rows"]):
                b[nd["out"]][off * cc:(off + nr) * cc] = b[nd["in"][k]][:nr * cc]
                off += nr
            return
        if L == "MASK":
            self._put(b, nd, self._in(b, nd, 0) * (at >= 0)[:, None])
            return
        if L == "SUM":
            self._put(b, nd, np.array([[self._in(b, nd, 0).sum()]]))
            return
        raise IRError("plan executor: forward op %s not implemented" % L)

    # ----------------------------------------------------------- backward
    def backward(self, b, atype, seed=1.0):
        pl = self.pl
        at = np.asarray(atype, dtype=np.int64)
        vb = [np.zeros(p["alloc"], dtype=np.float64) for p in pl.vslots_phys]
        vb[pl.vslot_map[pl.seed_lslot]][0] = float(seed)
        for nd in pl.vnodes_phys:
            self._bwd(nd, b, vb, at)
        return vb[pl.vslot_map[pl.vjp_out_lslot]]

    def _vput(self, vb, nd, x):
        r, c = nd["aux"]["rc"]
        vb[nd["out"]][:r * max(1, c)] =             np.asarray(x, dtype=np.float64).reshape(r, max(1, c)).ravel()

    def _vin(self, vb, nd, k):
        irc = nd["aux"].get("in_rc")
        r, c = (irc[k] if irc else nd["aux"]["rc"])
        return vb[nd["in"][k]][:r * max(1, c)].reshape(r, max(1, c))

    def _bwd(self, nd, b, vb, at):
        op, a = nd["op"], nd["aux"]
        L = OP_NAMES[op]
        r, c = a["rc"]
        g = self._vin(vb, nd, 0)
        if L == "COPY":
            x = -g if a.get("neg") else g
            if a.get("reduce"):
                x = x.sum(axis=0, keepdims=True)
            self._vput(vb, nd, x)
            return
        if L == "ADD_INTO":
            self._vput(vb, nd, vb[nd["out"]][:r * c].reshape(r, c) + g)
            return
        if L == "LINEAR_BWD":
            W = self._t(a["tensor"])
            if a["transpose_w"]:
                W = W.T
            self._vput(vb, nd, g @ W.T)
            return
        if L == "MUL_BWD_B":
            orc = a["other_rc"]
            o = b[a["other"]][:orc[0] * max(1, orc[1])].reshape(orc[0], max(1, orc[1]))
            x = g / o if a.get("inv") else g * o
            if a.get("reduce"):
                x = x.sum(axis=0, keepdims=True)
            self._vput(vb, nd, x)
            return
        if L == "TANH_BWD":
            y = b[a["y"]][:r * c].reshape(r, c)
            self._vput(vb, nd, g * (1.0 - y * y))
            return
        if L == "SIGMOID_BWD":
            y = b[a["y"]][:r * c].reshape(r, c)
            self._vput(vb, nd, g * y * (1.0 - y))
            return
        if L == "SILU_BWD":
            x = b[a["x"]][:r * c].reshape(r, c)
            s = _sigmoid(x)
            self._vput(vb, nd, g * (s + x * s * (1.0 - s)))
            return
        if L == "SCATTER":
            idx = np.asarray(a["rows"], dtype=np.int64)
            out = np.zeros((a["n_rows"], max(1, c)), dtype=np.float64)
            if idx.size:
                np.add.at(out, idx, g)
            self._vput(vb, nd, out)
            return
        if L == "CONCATSPLIT":
            o = a["offset"]
            self._vput(vb, nd, g[o:o + r])
            return
        if L == "MASK_BWD":
            self._vput(vb, nd, g * (at >= 0)[:, None])
            return
        if L == "SCALESHIFT_BWD":
            self._vput(vb, nd, g * self._t(a["scale"])[at][:, None])
            return
        if L == "SUM_BWD":
            self._vput(vb, nd, np.full((r, max(1, c)), g.ravel()[0]))
            return
        raise IRError("plan executor: backward op %s not implemented" % L)
