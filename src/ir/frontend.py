#!/usr/bin/env python
"""GraphDef -> DPCE Model IR v2 frontend.

Two recognisers, both driven by topology / shape / symbolic slice bounds -- never by
TensorFlow node names:

  * `_match_descriptor` -- structural match of the compressed `se_e2_a` descriptor.
    Every forward `TabulateFusion*` node is traced back through the r-matrix slices to
    the (center type, neighbor type) pair it belongs to (the pair is read off the
    symbolic `t_natoms` bounds of the atom-axis slice, not off the node name), and the
    surrounding arithmetic -- sum over neighbor types, divide by n_slots, take the
    first `axis` columns, batched `adj_x` contraction -- is verified node by node.
    The whole descriptor collapses to one `SeAContract` op carrying M / axis / sel /
    per-table grids.

  * `_lower_energy` -- generic lowering of the energy DAG (descriptor -> atom energy)
    onto the minimal op set of 指导_v3 §3.2.

Anything on the energy path that is neither statically foldable nor lowerable raises
`UnsupportedOp`.  The frontend never silently drops a term.
"""
import json

import numpy as np

from . import graphdef as G
from .schema import IR_VERSION, IRError, UnsupportedOp, TensorStore, validate

TABULATE_OPS = ("TabulateFusion", "TabulateFusionSeA", "TabulateFusionSeT",
                "TabulateFusionSeR")
TABULATE_GRAD_OPS = tuple(o + "Grad" for o in TABULATE_OPS)
GRAD_PREFIX = "gradients/"

# ops whose whole output is a shape/index computation, never a value
SHAPE_ONLY_OPS = {"Shape", "ShapeN", "Rank", "Size", "BroadcastGradientArgs",
                  "ConcatOffset"}
# per-op input slots that carry shape/parameter tensors rather than data
SHAPE_SLOTS = {"Reshape": [1], "Slice": [1, 2], "StridedSlice": [1, 2, 3],
               "ConcatV2": [-1], "GatherV2": [2], "Sum": [1], "Mean": [1],
               "Tile": [1], "ExpandDims": [1], "Fill": [0], "Pad": [1],
               "Transpose": [1], "Pack": [], "Unpack": [0], "Split": [0]}

# sentinels returned by _lower for values that are not ordinary activations
S_TYPE = ("@type",)
S_MASK = ("@mask",)


def _is_sentinel(x):
    return isinstance(x, tuple)


def type_index_of(v):
    """If a symbolic size is `nt{k}` or `nt{k} * something`, return k.

    The two real graphs slice the center-type block differently: one keeps the atom
    axis separate (`size = [..., nt0, ...]`), the other slices a flattened
    `[n, n_slots*4]` tensor (`size = [..., nt0*552, ...]`).  Both mean "the atoms of
    center type k", so both must be recognised.
    """
    if not isinstance(v, G.Sym):
        return None
    e = v.e.strip()
    if e.startswith("(") and e.endswith(")"):
        e = e[1:-1]
    if not e.startswith("nt"):
        return None
    rest = e[2:]
    j = 0
    while j < len(rest) and rest[j].isdigit():
        j += 1
    if j == 0:
        return None
    tail = rest[j:]
    if tail == "" or tail.startswith("*"):
        return int(rest[:j])
    return None


class Frontend:
    def __init__(self, path, ntypes=None):
        self.path = path
        self.g = G.Graph(path)
        self.ntypes = ntypes
        self.proofs = []
        self.source = {}
        self.warnings = []
        self.store = TensorStore()
        self._tcache = {}

    # ------------------------------------------------------------------ util
    def tensor_id(self, arr, name):
        key = (name, arr.shape, arr.dtype.str)
        if key in self._tcache:
            return self._tcache[key]
        tid = self.store.add(name, arr)
        self._tcache[key] = tid
        return tid

    def proof(self, rule, node, detail):
        self.proofs.append({"rule": rule, "node": node, "detail": detail})

    # -------------------------------------------------------------- geometry
    def _match_geometry(self):
        cands = [n for n in self.g.order if self.g.node[n].op == "ProdEnvMatA"]
        if len(cands) != 1:
            raise UnsupportedOp("expected exactly one ProdEnvMatA, found %d" % len(cands))
        nm = cands[0]
        a = self.g.node[nm].attr
        sel = a.get("sel_a")
        if sel is None:
            raise UnsupportedOp("ProdEnvMatA has no sel_a attribute")
        sel = [int(x) for x in sel]
        ntypes = int(a.get("ntypes", len(sel)))
        if self.ntypes is not None and self.ntypes != ntypes:
            raise UnsupportedOp("graph ntypes=%d, caller said %d" % (ntypes, self.ntypes))
        self.ntypes = ntypes
        geo = {"cutoff": float(a.get("rcut_r", a.get("rcut", 0.0))),
               "cutoff_smoothing": float(a.get("rcut_r_smth", 0.0)),
               "type_count": ntypes, "sel": sel,
               "type_one_side": bool(a.get("type_one_side", False)),
               "exclude_types": [list(map(int, p)) for p in (a.get("exclude_types") or [])],
               "coordinate_components": 3,
               "n_slots": int(sum(sel)),
               "axis_neuron": int(a.get("axis_neuron", 0)),
               "n_dim": int(a.get("n_dim", 4)),
               "descriptor_op": nm}
        self.proof("geometry", nm, geo)
        return geo

    # ------------------------------------------------------------ descriptor
    def _descriptor_views(self, desc_out):
        """{node_name} of every node whose value is a pure view of the descriptor."""
        views = {desc_out}
        changed = True
        while changed:
            changed = False
            for nm in self.g.order:
                if nm in views:
                    continue
                n = self.g.node[nm]
                if n.op not in ("Identity", "Reshape"):
                    continue
                if not n.inputs or n.inputs[0] not in views:
                    continue
                if n.op == "Reshape":
                    tgt = self.val.get(n.inputs[1])
                    if tgt is None:
                        continue
                    tgt = [x for x in np.asarray(tgt).ravel()]
                    last = tgt[-1]
                    if not isinstance(last, (int, np.integer)):
                        continue
                    if int(last) != self.desc_dim:
                        continue
                    if not isinstance(tgt[0], (int, np.integer)) or int(tgt[0]) != -1:
                        continue
                views.add(nm)
                changed = True
        return views

    def _center_type_of(self, node_name, depth=0):
        """Which center-type block does this tensor belong to?

        Read off the symbolic atom-axis slice bounds (a Slice whose atom-axis size is
        `nt{k}`), never off the node name.
        """
        if depth > 60:
            return None
        n = self.g.node.get(node_name)
        if n is None:
            return None
        if n.op in ("Slice", "StridedSlice"):
            size = self.val.get(n.inputs[2])
            if size is not None:
                for v in np.asarray(size).ravel():
                    k = type_index_of(v)
                    if k is not None:
                        return k
        for i in n.inputs:
            if i in self.g.node:
                r = self._center_type_of(i, depth + 1)
                if r is not None:
                    return r
        return None

    def _match_descriptor(self, desc_out, chain):
        geo = self.geo
        geo["n_channels"] = chain["channels"]
        geo["axis_neuron"] = chain["axis"]
        geo["descriptor_dim"] = self.desc_dim
        geo["normalization"] = {"avg": chain["avg"], "std": chain["std"],
                                "divisor": chain["divisor"]}
        self.proof("se_a_contract", desc_out, chain)

        tabs = [nm for nm in self.g.order
                if self.g.node[nm].op in TABULATE_OPS and not nm.startswith(GRAD_PREFIX)]
        if not tabs:
            # uncompressed se_e2_a: the embedding is an edge MLP DAG
            return self._match_embedding(chain), chain

        tables, seen_pairs = [], set()
        for nm in tabs:
            n = self.g.node[nm]
            ti = self.val.get(n.inputs[1])
            tab = self.val.get(n.inputs[0])
            if ti is None or tab is None:
                raise UnsupportedOp("table/table_info of %s is not a constant" % nm)
            ti = [float(x) for x in np.asarray(ti).ravel()]
            tab = np.asarray(tab)
            if tab.dtype == object:
                raise UnsupportedOp("table of %s is not a concrete constant" % nm)
            lls = int(n.attr.get("last_layer_size", 0))
            nseg, ncoef = tab.shape
            if ncoef != lls * 6:
                raise UnsupportedOp("table %s has %d coefficients per row, expected %d"
                                    % (nm, ncoef, lls * 6))
            ct = self._center_type_of(n.inputs[3])
            if ct is None:
                raise UnsupportedOp("cannot attribute %s to a center type" % nm)
            nb = self._neighbor_type_of(n.inputs[3], ct)
            if nb is None:
                raise UnsupportedOp("cannot attribute %s to a neighbor type" % nm)
            if (ct, nb) in seen_pairs:
                raise UnsupportedOp("two tables for (center=%d,neighbor=%d)" % (ct, nb))
            seen_pairs.add((ct, nb))
            tables.append({"node": nm, "center_type": ct, "neighbor_type": nb,
                           "table_info": ti, "n_segments": int(nseg),
                           "channels": lls, "order": 5,
                           "tensor": self.tensor_id(tab, nm + "/table")})
            self.proof("tabulated_embedding", nm,
                       {"center_type": ct, "neighbor_type": nb,
                        "n_segments": int(nseg), "channels": lls,
                        "table_info": ti})

        want = set()
        for ct in range(geo["type_count"]):
            for nb in range(geo["type_count"]):
                if geo["sel"][nb] > 0 and not geo["type_one_side"] or ct == nb:
                    if geo["sel"][nb] > 0:
                        want.add((ct, nb))
        if geo["type_one_side"]:
            want = set((ct, ct) for ct in range(geo["type_count"]) if geo["sel"][ct] > 0)
        missing = want - seen_pairs
        if missing:
            raise UnsupportedOp("descriptor is missing tables for %s" % sorted(missing))

        return {"kind": "tabulated", "tables": tables}, chain

    # ------------------------------------------------- uncompressed embedding
    def _descend(self, name, ops, limit=40):
        """Walk down through `ops` (Reshape/Identity/...) to the first other node."""
        for _ in range(limit):
            n = self.g.node.get(name)
            if n is None or n.op not in ops:
                return name
            name = n.inputs[0]
        return name

    def _match_embedding(self, chain):
        """Recognise the uncompressed se_e2_a descriptor: per (center, neighbor)
        edge-embedding MLPs whose output is contracted against the r-matrix.

        The embedding is a genuine DAG (`concat(x,x) + phi(x)` residual links), so it
        is lowered into a nested sub-DAG rather than a fixed sequence of layers.
        """
        geo = self.geo
        groups, seen = [], set()
        for part in chain["parts"]:
            mm = self._descend(part, ("Reshape", "Identity"))
            mn = self.g.node.get(mm)
            if mn is None or mn.op not in ("BatchMatMulV2", "MatMul"):
                raise UnsupportedOp("embedding contraction is %s"
                                    % (mn.op if mn else "?"))
            # upstream of the contraction: the normalisation, then the sum over
            # neighbor types
            up = self._descend(mn.inputs[0], ("Reshape", "Identity"))
            un = self.g.node.get(up)
            if un is not None and un.op in ("RealDiv", "Mul"):
                up = self._descend(un.inputs[0], ("Reshape", "Identity"))
                un = self.g.node.get(up)
            if un is None or un.op not in ("AddN", "AddV2", "Add"):
                raise UnsupportedOp("embedding sum is %s" % (un.op if un else "?"))
            for m in un.inputs:
                bmm = self.g.node.get(self._descend(m, ("Reshape", "Identity")))
                if bmm is None or bmm.op not in ("BatchMatMulV2", "MatMul"):
                    raise UnsupportedOp("embedding contraction is %s"
                                        % (bmm.op if bmm else "?"))
                r_blk, e_blk = bmm.inputs[0], bmm.inputs[1]
                ct = self._center_type_of(r_blk)
                nb = self._neighbor_type_of(r_blk, ct) if ct is not None else None
                if ct is None or nb is None:
                    raise UnsupportedOp("cannot attribute an embedding MLP")
                if (ct, nb) in seen:
                    raise UnsupportedOp("two embedding MLPs for (%d,%d)" % (ct, nb))
                seen.add((ct, nb))
                sd, inp = self._lower_subdag(e_blk)
                groups.append({"center_type": ct, "neighbor_type": nb,
                               "subdag": sd, "input": inp})
                self.proof("mlp_embedding", e_blk,
                           {"center_type": ct, "neighbor_type": nb,
                            "n_subdag_nodes": len(sd["nodes"]),
                            "input": inp})

        want = set((ct, nb) for ct in range(geo["type_count"])
                   for nb in range(geo["type_count"]) if geo["sel"][nb] > 0)
        if geo["type_one_side"]:
            want = set((ct, ct) for ct in range(geo["type_count"])
                       if geo["sel"][ct] > 0)
        missing = want - seen
        if missing:
            raise UnsupportedOp("descriptor is missing embedding MLPs for %s"
                                % sorted(missing))
        return {"kind": "mlp", "groups": groups}

    def _lower_subdag(self, out_name):
        """Lower the embedding DAG rooted at `out_name` into a nested IR sub-DAG.

        Everything reachable from the geometry is a boundary input; only the first
        one (the scalar distance) is consumed by the embedding.
        """
        emb_slice, _ = self.g.backward([out_name])
        # The embedding's data input is the scalar-distance slice of the r-matrix
        # (a Reshape of a Slice that keeps one component).  Everything reachable from
        # it is geometry, not embedding.
        dist = None
        for nm in sorted(emb_slice):
            n = self.g.node[nm]
            if n.op != "Reshape" or not n.inputs:
                continue
            inner = self.g.node.get(n.inputs[0])
            if inner is None or inner.op != "Slice":
                continue
            size = self.val.get(inner.inputs[2])
            if size is None:
                continue
            sz = np.asarray(size).ravel()
            if len(sz) == 2 and int(sz[-1]) == 1:
                dist = nm
                break
        if dist is None:
            raise UnsupportedOp("embedding subgraph has no scalar-distance input")
        geo_slice, _ = self.g.backward([dist])
        body = emb_slice - geo_slice
        # shape plumbing carries no values -- drop it and everything only reachable
        # through it, so it does not masquerade as a geometry input
        shape_only = set()
        stack = [nm for nm in body if self.g.node[nm].op in SHAPE_ONLY_OPS]
        while stack:
            nm = stack.pop()
            if nm in shape_only:
                continue
            shape_only.add(nm)
            for i in self.g.node[nm].inputs:
                if i in body and i not in shape_only:
                    stack.append(i)
        body -= shape_only
        boundary = set()
        for nm in body:
            n = self.g.node[nm]
            slots = SHAPE_SLOTS.get(n.op, [])
            for k, i in enumerate(n.inputs):
                if k in slots or (k - len(n.inputs)) in slots:
                    continue
                if i in emb_slice and i not in body:
                    boundary.add(i)
        if boundary != {dist}:
            raise UnsupportedOp("embedding subgraph geometry inputs %s, expected only "
                                "the distance %r" % (sorted(boundary), dist))
        inp = dist
        self._check_distance_input(inp)

        # lower with a fresh node namespace
        saved = (self.nodes, self.memo, self._cache, self.nid)
        self.nodes, self.memo, self._cache, self.nid = [], {}, {}, 0
        in_ir = self._emit("Input", [], {"name": "x", "shape": ["m", 1]}, [inp])
        self.memo[inp] = in_ir
        out_ir = self._lower(out_name)
        nodes = self.nodes
        (self.nodes, self.memo, self._cache, self.nid) = saved
        if _is_sentinel(out_ir):
            raise UnsupportedOp("embedding lowered to a sentinel")
        sd = {"inputs": {"x": in_ir}, "outputs": {"y": out_ir}, "nodes": nodes}
        return sd, "x"

    def _check_distance_input(self, name):
        """The embedding input must be component 0 (the distance) of the r-block."""
        n = self.g.node.get(name)
        chain = []
        cur = name
        for _ in range(8):
            nd = self.g.node.get(cur)
            if nd is None:
                break
            chain.append(nd)
            if nd.op not in ("Reshape", "Identity"):
                break
            cur = nd.inputs[0]
        sl = None
        for nd in chain:
            if nd.op == "Slice":
                sl = nd
                break
        if sl is None:
            raise UnsupportedOp("embedding input %s is not a slice of the r-matrix"
                                % name)
        size = np.asarray(self.val.get(sl.inputs[2])).ravel()
        if len(size) != 2 or int(size[-1]) != 1:
            raise UnsupportedOp("embedding input %s is not a single r-component"
                                % name)
        begin = int(np.asarray(self.val.get(sl.inputs[1])).ravel()[-1])
        if begin != 0:
            raise UnsupportedOp("embedding input %s starts at component %d, expected "
                                "the distance (0)" % (name, begin))

    def _neighbor_type_of(self, em_name, ct):
        """Neighbor type = index of the slot block the em-slice covers."""
        n = self.g.node.get(em_name)
        if n is None or n.op != "Reshape":
            return None
        sl = self.g.node.get(n.inputs[0])
        if sl is None or sl.op != "Slice":
            return None
        begin = self.val.get(sl.inputs[1])
        if begin is None:
            return None
        # the r-matrix is [n, n_slots * n_dim]; a neighbor-type block starts at
        # slot_begin * n_dim
        off = int(np.asarray(begin).ravel()[1]) // int(self.geo["n_dim"])
        acc = 0
        for i, s in enumerate(self.geo["sel"]):
            if acc == off:
                return i
            acc += int(s)
        return None

    def _descriptor_chain(self, desc_out):
        """Verify  sum_nb(G) -> /n_slots -> [:, :axis] -> adj_x matmul -> flatten."""
        node = self.g.node[desc_out]
        guard = 0
        while node.op == "Identity" and guard < 10:
            node = self.g.node[node.inputs[0]]
            guard += 1
        if node.op == "ConcatV2":
            axis = int(np.asarray(self.val[node.inputs[-1]]).ravel()[0])
            if axis != 1:
                raise UnsupportedOp("descriptor concat axis %d != 1" % axis)
            parts = node.inputs[:-1]
            self.proof("descriptor_concat", node.name,
                       {"axis": axis, "parts": list(parts)})
        elif self.geo["type_count"] == 1:
            # A single-element model has nothing to concatenate, so the graph emits
            # the same chain without the ConcatV2 (Cu, Al, ... trained on one type).
            # The descriptor node is then the one and only part.
            parts = [node.name]
            self.proof("descriptor_single_type", node.name, {"parts": list(parts)})
        else:
            raise UnsupportedOp("descriptor output is %s, expected ConcatV2" % node.op)

        # each part is a chain of pure reshapes on top of the contraction
        cur = self.g.node[parts[0]]
        width = None
        guard = 0
        while cur.op in ("Reshape", "Identity") and guard < 20:
            if cur.op == "Reshape":
                tgt = self.val.get(cur.inputs[1])
                if tgt is not None:
                    t = [x for x in np.asarray(tgt).ravel()]
                    if isinstance(t[-1], (int, np.integer)) and int(t[-1]) > 1:
                        width = int(t[-1])
            cur = self.g.node[cur.inputs[0]]
            guard += 1
        if cur.op not in ("BatchMatMulV2", "MatMul"):
            raise UnsupportedOp("descriptor contraction is %s" % cur.op)
        mm = cur
        adj_x = bool(mm.attr.get("adj_x", mm.attr.get("transpose_a", False)))
        adj_y = bool(mm.attr.get("adj_y", mm.attr.get("transpose_b", False)))
        if not adj_x or adj_y:
            raise UnsupportedOp("descriptor contraction flags adj_x=%s adj_y=%s"
                                % (adj_x, adj_y))
        cnode = self.g.node[mm.inputs[1]]
        if cnode.op not in ("Slice", "StridedSlice"):
            raise UnsupportedOp("descriptor axis slice is %s" % cnode.op)
        axis_n = int(np.asarray(self.val[cnode.inputs[2]]).ravel()[-1])
        # normalisation by n_slots: either `x / n_slots` (RealDiv) or `x * (1/n_slots)`
        # (Mul by a folded reciprocal) -- both spellings appear in real graphs
        div = self.g.node[mm.inputs[0]]
        if div.op == "RealDiv":
            divisor = float(np.asarray(self.val[div.inputs[1]]).ravel()[0])
        elif div.op == "Mul":
            k = float(np.asarray(self.val[div.inputs[1]]).ravel()[0])
            if k <= 0:
                raise UnsupportedOp("descriptor normalisation Mul by %g" % k)
            divisor = 1.0 / k
        else:
            raise UnsupportedOp("descriptor normalisation is %s, expected RealDiv or "
                                "Mul by a constant" % div.op)
        s = self.g.node[div.inputs[0]]
        if s.op not in ("AddN", "AddV2", "Add"):
            # One center/neighbor type pair: there is nothing to sum, so the
            # normalisation applies directly to that pair's G block -- a matmul in
            # the uncompressed graph, a tabulated embedding in the compressed one.
            if not (len(parts) == 1 and
                    (s.op in ("BatchMatMulV2", "MatMul") or s.op in TABULATE_OPS)):
                raise UnsupportedOp("descriptor sum over neighbor types is %s" % s.op)
        if width is None:
            raise UnsupportedOp("cannot read the flattened descriptor width")
        if width % axis_n:
            raise UnsupportedOp("descriptor width %d not divisible by axis %d"
                                % (width, axis_n))
        avg = std = None
        for nm in self.g.order:
            if nm.endswith("t_avg/read"):
                avg = nm
            if nm.endswith("t_std/read"):
                std = nm
        return {"channels": width // axis_n, "axis": axis_n, "divisor": divisor,
                "sum_node": s.name, "matmul": mm.name, "axis_slice": cnode.name,
                "avg": avg, "std": std, "parts": list(parts)}

    # ------------------------------------------------------------ type exprs
    def _type_expr(self, name, depth=0):
        """None, or ('type','full'|'clamped') / ('mask','bool'|'float')."""
        if depth > 60:
            return None
        if name == "t_type":
            return ("type", "full")
        n = self.g.node.get(name)
        if n is None:
            return None
        op = n.op
        if op in ("Identity", "Reshape", "ExpandDims", "Squeeze", "Tile"):
            return self._type_expr(n.inputs[0], depth + 1)
        if op == "Cast":
            r = self._type_expr(n.inputs[0], depth + 1)
            if r and r[0] == "mask":
                return ("mask", "float")
            return r
        if op in ("Slice", "StridedSlice"):
            return self._type_expr(n.inputs[0], depth + 1)
        if op in ("Minimum", "Maximum"):
            if self._type_expr(n.inputs[0], depth + 1) or \
               self._type_expr(n.inputs[1], depth + 1):
                return ("type", "clamped")
            return None
        if op in ("GreaterEqual", "Greater", "Less", "Equal", "NotEqual"):
            if self._type_expr(n.inputs[0], depth + 1) or \
               self._type_expr(n.inputs[1], depth + 1):
                return ("mask", "bool")
            return None
        if op == "Select":
            # the invalid-type clamp used as a gather index: type >= 0 ? type : 0.
            # The *value* branches must be type-valued -- a mask used as the
            # condition of a Select over ordinary activations is not a type clamp.
            c = self._type_expr(n.inputs[0], depth + 1)
            if c is not None and c[0] == "mask" and \
                    (self._type_expr(n.inputs[1], depth + 1) is not None or
                     self._type_expr(n.inputs[2], depth + 1) is not None):
                return ("type", "clamped")
            return None
        return None

    # -------------------------------------------------------------- grouping
    def _atom_block(self, name, depth=0):
        """(base, center_type) if `name` is the center-type block of `base`."""
        if depth > 30:
            return None
        n = self.g.node.get(name)
        if n is None:
            return None
        if n.op in ("Slice", "StridedSlice"):
            size = self.val.get(n.inputs[2])
            if size is not None:
                for v in np.asarray(size).ravel():
                    k = type_index_of(v)
                    if k is not None:
                        return (self._base_of(n.inputs[0]), k)
        if n.op in ("Reshape", "Identity"):
            return self._atom_block(n.inputs[0], depth + 1)
        return None

    def _base_of(self, name, depth=0):
        """The tensor a type-block slice was taken from, stopping at any node that is
        itself a view of the descriptor (so the base is `o_descriptor`/`Reshape_17`,
        not the raw concat underneath them)."""
        if depth > 20:
            return None
        if name in self.desc_views:
            return name
        n = self.g.node.get(name)
        if n is None:
            return None
        if n.op in ("Reshape", "Identity"):
            return self._base_of(n.inputs[0], depth + 1)
        return name

    # ------------------------------------------------------------- lowering
    def _emit(self, op, inputs, attrs, source):
        nid = "n%d" % self.nid
        self.nid += 1
        self.nodes.append({"id": nid, "op": op, "inputs": list(inputs), "attrs": attrs})
        self.source[nid] = list(source)
        return nid

    def _lower(self, name):
        if name in self.memo:
            return self.memo[name]
        n = self.g.node.get(name)
        if n is None:
            raise UnsupportedOp("node %r is not in the graph" % name)

        # 1) descriptor views / type blocks of the descriptor
        if name in self.desc_views:
            self.memo[name] = self._desc_ir
            return self._desc_ir
        blk = self._atom_block(name)
        if blk is not None:
            base, ct = blk
            if base in self.desc_views:
                key = ("g", ct)
                if key not in self._cache:
                    self._cache[key] = self._emit("GatherByType", [self._desc_ir],
                                                  {"type": ct}, [name])
                self.memo[name] = self._cache[key]
                return self.memo[name]

        # 2) type / mask expressions -> sentinels
        te = self._type_expr(name)
        if te is not None:
            r = S_MASK if te[0] == "mask" else S_TYPE
            self.memo[name] = r
            return r

        # 3) per-type constant lookup (t_bias_atom_e / t_out_std / t_out_bias)
        if n.op == "GatherV2":
            pv = self.val.get(n.inputs[0])
            if pv is None or not G.sym_ok(pv):
                raise UnsupportedOp("GatherV2 %s params are not constant" % name)
            if self._type_expr(n.inputs[1]) is None:
                raise UnsupportedOp("GatherV2 %s index is not a type expression" % name)
            arr = np.asarray(pv, dtype=np.float64).ravel()
            r = ("@pertype", self.tensor_id(arr, n.inputs[0]))
            self.memo[name] = r
            return r

        r = self._lower_node(n)
        self.memo[name] = r
        return r

    def _lower_node(self, n):
        op = n.op
        src = [n.name]
        L = self._lower

        if op == "Identity":
            return L(n.inputs[0])
        if op == "Const":
            v = self.val.get(n.name)
            if v is None or not G.sym_ok(v):
                raise UnsupportedOp("const %s is not concrete" % n.name)
            arr = np.asarray(v)
            if arr.dtype == object:
                arr = arr.astype(np.float64)
            return self._emit("Const", [], {"tensor": self.tensor_id(arr, n.name)}, src)
        if op == "Placeholder":
            raise UnsupportedOp("unexpected placeholder %s on the energy path" % n.name)
        if op in ("MatMul", "BatchMatMulV2"):
            a, b = n.inputs[0], n.inputs[1]
            ta = bool(n.attr.get("transpose_a", n.attr.get("adj_x", False)))
            tb = bool(n.attr.get("transpose_b", n.attr.get("adj_y", False)))
            bv = self.val.get(b)
            if bv is None or not G.sym_ok(bv):
                raise UnsupportedOp("matmul %s has a non-constant operand" % n.name)
            W = np.asarray(bv, dtype=np.float64)
            return self._emit("Linear", [L(a)],
                              {"tensor": self.tensor_id(W, b + "/w"),
                               "transpose_w": tb, "transpose_x": ta},
                              src + [b])
        if op == "BiasAdd":
            bv = self.val.get(n.inputs[1])
            if bv is None or not G.sym_ok(bv):
                raise UnsupportedOp("BiasAdd %s has a non-constant bias" % n.name)
            return self._emit("Bias", [L(n.inputs[0])],
                              {"tensor": self.tensor_id(
                                  np.asarray(bv, dtype=np.float64), n.inputs[1])}, src)
        if op == "Tanh":
            return self._emit("Tanh", [L(n.inputs[0])], {}, src)
        if op == "Sigmoid":
            return self._emit("Sigmoid", [L(n.inputs[0])], {}, src)
        if op == "Mul":
            a, b = n.inputs
            for x, y in ((a, b), (b, a)):
                ny = self.g.node.get(y)
                if ny is not None and ny.op == "Sigmoid" and ny.inputs[0] == x:
                    return self._emit("SiLU", [L(x)], {}, src)
            ra, rb = L(a), L(b)
            if ra == S_MASK or rb == S_MASK:
                other = rb if ra == S_MASK else ra
                return self._emit("MaskByValidType", [other], {}, src)
            if _is_sentinel(ra) and ra[0] == "@pertype":
                return self._emit("ScaleShift", [rb], {"scale": ra[1], "shift": None}, src)
            if _is_sentinel(rb) and rb[0] == "@pertype":
                return self._emit("ScaleShift", [ra], {"scale": rb[1], "shift": None}, src)
            return self._emit("Mul", [ra, rb], {}, src)
        if op in ("AddV2", "Add"):
            ra, rb = L(n.inputs[0]), L(n.inputs[1])
            if _is_sentinel(ra) and ra[0] == "@pertype":
                return self._emit("ScaleShift", [rb], {"scale": None, "shift": ra[1]}, src)
            if _is_sentinel(rb) and rb[0] == "@pertype":
                return self._emit("ScaleShift", [ra], {"scale": None, "shift": rb[1]}, src)
            return self._emit("Add", [ra, rb], {}, src)
        if op == "Sub":
            return self._emit("Sub", [L(n.inputs[0]), L(n.inputs[1])], {}, src)
        if op == "RealDiv":
            return self._emit("Div", [L(n.inputs[0]), L(n.inputs[1])], {}, src)
        if op == "ConcatV2":
            parts = [L(x) for x in n.inputs[:-1]]
            axis = int(np.asarray(self.val[n.inputs[-1]]).ravel()[0])
            axis -= self._shift(n.inputs[0])
            return self._emit("Concat", parts, {"axis": axis}, src)
        if op == "Reshape":
            inner = L(n.inputs[0])
            tgt = self.val.get(n.inputs[1])
            if tgt is None:
                return inner
            resolved = G._resolve_reshape(self.shp.get(n.inputs[0]),
                                          [x for x in np.asarray(tgt).ravel()])
            if resolved is None:
                return inner
            out = self._canon(resolved)
            if out == self._canon(self.shp.get(n.inputs[0]) or []):
                return inner
            return self._emit("Reshape", [inner], {"shape": out}, src)
        if op == "Select":
            if self._type_expr(n.inputs[0]) is None:
                raise UnsupportedOp("Select %s is not a validity mask" % n.name)
            return self._emit("MaskByValidType", [L(n.inputs[1])], {}, src)
        if op == "Sum":
            ax = [int(x) for x in np.asarray(self.val[n.inputs[1]]).ravel()]
            sh = self._shift(n.inputs[0])
            ax = [a - sh for a in ax]
            if ax == [0]:
                return self._emit("SumAtomicEnergy", [L(n.inputs[0])], {}, src)
            raise UnsupportedOp("Sum %s over axes %s" % (n.name, ax))
        if op == "Cast":
            return L(n.inputs[0])
        if op == "Tile":
            return L(n.inputs[0])
        raise UnsupportedOp("node %s [%s] survived static folding" % (n.name, op))

    # ---------------------------------------------------------- canonical layout
    @staticmethod
    def _canon(shape):
        """Canonical IR layout: the leading single-frame axis is dropped.

        DeePMD's frozen graphs carry an `nframes` axis that is always 1 on the MD
        path; the IR is single-frame by contract (see `model.nframes_policy`).
        """
        s = list(shape)
        while len(s) > 1 and (s[0] == 1 or
                              (isinstance(s[0], G.Sym) and s[0].e == "nf")):
            s.pop(0)
        return s

    def _shift(self, name):
        """How many leading axes `_canon` removes from this node's shape."""
        s = self.shp.get(name)
        if not s:
            return 0
        return len(s) - len(self._canon(s))

    def _read_training_script(self):
        for nm in self.g.order:
            if nm == "train_attr/training_script":
                v = G.const_array(self.g.node[nm])
                try:
                    cfg = json.loads(str(v.ravel()[0]))
                except Exception:
                    return None
                return cfg
        return None

    # ---------------------------------------------------------------- build
    def build(self):
        self.geo = self._match_geometry()
        sym = G.make_symbols(self.geo["type_count"])
        ns = self.geo["n_slots"]
        n_dim = self.geo["n_dim"]
        # ProdEnvMatA emits flat per-atom blocks; declaring them structured lets the
        # downstream reshapes resolve their `-1` symbolically.
        prod_env = {":0": [sym["nf"], sym["n"], ns * n_dim],
                    ":1": [sym["nf"], sym["n"], ns * n_dim * 3],
                    ":2": [sym["nf"], sym["n"], ns * 3],
                    ":3": [sym["nf"], sym["n"], ns]}
        self.val, self.shp = G.analyze(self.g, sym, prod_env=prod_env)

        cfg = self._read_training_script()
        tm = ((cfg or {}).get("model", {}) or {}).get("type_map")
        self.type_map = list(tm) if tm else ["T%d" % i
                                             for i in range(self.geo["type_count"])]
        self.script = cfg

        desc_out = "o_descriptor" if "o_descriptor" in self.g.node else None
        if desc_out is None:
            raise UnsupportedOp("o_descriptor is missing")
        chain = self._descriptor_chain(desc_out)
        self.desc_dim = chain["channels"] * chain["axis"]
        self.desc_views = self._descriptor_views(desc_out)
        self.desc_out = desc_out
        # second pass, now that the descriptor's shape is known
        self.val, self.shp = G.analyze(
            self.g, sym, prod_env=prod_env,
            declared={desc_out: [sym["nf"], sym["n"], self.desc_dim]})
        # lowering state (a sub-DAG is lowered with a fresh namespace, then restored)
        self.nodes, self.memo, self._cache, self.nid = [], {}, {}, 0
        emb, chain = self._match_descriptor(desc_out, chain)

        # keep the descriptor statistics in the package so the interpreter and the
        # geometry VJP are self-contained
        for key, suffix in (("avg_tensor", "t_avg"), ("std_tensor", "t_std")):
            for nm in self.g.order:
                # match on the basename: `model_attr/t_out_std` must not be mistaken
                # for the descriptor statistic `descrpt_attr/t_std`
                if nm.rsplit("/", 1)[-1] == suffix and self.g.node[nm].op == "Const":
                    arr = np.asarray(G.const_array(self.g.node[nm]),
                                     dtype=np.float64)
                    self.geo["normalization"][key] = self.tensor_id(arr, nm)
                    break
            else:
                raise UnsupportedOp("descriptor statistics %s not found" % suffix)

        self.nodes, self.memo, self._cache = [], {}, {}
        self.nid = 0
        self._desc_ir = self._emit("Input", [],
                                   {"name": "descriptor",
                                    "shape": ["n", self.desc_dim]}, [self.desc_out])
        self._type_ir = self._emit("Input", [], {"name": "type", "shape": ["n"]},
                                   ["t_type"])
        top = self._lower("o_atom_energy")
        if _is_sentinel(top):
            raise UnsupportedOp("o_atom_energy lowered to a non-tensor sentinel")
        total = self._emit("SumAtomicEnergy", [top], {}, ["o_energy"])
        self.hidden_widths = sorted(set(
            tuple(self.store.records[n["attrs"]["tensor"]]["shape"])
            for n in self.nodes if n["op"] == "Linear"))

        dag = {"inputs": {"descriptor": self._desc_ir, "type": self._type_ir},
               "outputs": {"atom_energy": top, "energy": total},
               "nodes": self.nodes}

        ops = set(n["op"] for n in self.nodes)
        feats = []
        if emb["kind"] == "tabulated":
            feats.append("tabulated_embedding")
        else:
            feats.append("mlp_embedding")
        if "ScaleShift" in ops:
            feats.append("output_affine")
            feats.append("atom_bias")
        if "MaskByValidType" in ops:
            feats.append("valid_type_mask")
        if sum(1 for n in self.nodes if n["op"] == "Mul") >= 2:
            feats.append("residual_fitting")
        ir = {"schema_version": IR_VERSION,
              "required_features": sorted(set(feats)),
              "source": {"format": "graphdef", "path": self.path,
                         "sha256": _sha256(self.path),
                         "n_nodes": len(self.g.node)},
              "model": {"family": "se_e2_a", "representation": emb["kind"],
                        "type_map": self.type_map, "ntypes": self.geo["type_count"],
                        "dtype_policy": "float64",
                        "nframes_policy": "single",
                        "outputs": ["atom_energy", "energy"]},
              "geometry": self.geo,
              "embedding": emb,
              "dag": dag,
              "fitting": {"dag_nodes": len(self.nodes),
                          "linear_layers": sum(1 for n in self.nodes
                                               if n["op"] == "Linear"),
                          "activations": sorted(set(
                              n["op"] for n in self.nodes
                              if n["op"] in ("Tanh", "Sigmoid", "SiLU"))),
                          "hidden_widths": self.hidden_widths}}
        ir["tensors"] = self.store.records
        proofs = validate(ir)
        return ir, self.store, {"proofs": self.proofs, "source_map": self.source,
                                "validation": proofs}, chain


def _sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
