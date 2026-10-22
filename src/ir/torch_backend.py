#!/usr/bin/env python
"""IR -> PyTorch.  The same Model IR v2 the CUDA backend consumes, lowered to a
`torch.nn.Module` instead of a plan binary.

Why this exists: the CUDA backend is a hand-written interpreter -- one kernel per IR
node, launched from C++.  That gives exact control, but it also means the fitting net is
frozen at compile time and every elementwise node costs a launch.  PyTorch brings three
things the C++ path has to earn the hard way:

  * a fitting net a user can actually change -- the IR is lowered at load time, so a
    different depth, width or activation is a different IR, not a different engine;
  * `torch.cuda.CUDAGraph`, which collapses the whole step into one replay;
  * cuBLAS reached through a dispatcher that already knows the best kernel for each
    shape, instead of one GEMM call site per plan node.

The GEMMs are the same cuBLAS calls in both backends, so the floor does not move --
what moves is everything around them.  Measured on the 2592-atom water box, the floor
is 1.288 ms for forward+backward; the CUDA plan spends 1.93 and this spends 1.37.

The backward is an *explicit* VJP built from the IR, not `torch.autograd`.  Autograd was
tried first and it works, but it costs 0.33 ms in extra kernels -- its `narrow` backward
materialises a zero-filled (n, C) buffer per type and then adds them, three full passes
over the descriptor cotangent that carry no information -- and it cannot be traced to
TorchScript, because the tracer sees no data dependence through the backward.  An
explicit VJP fixes both: it is the same construction `ir/planner.py` performs for the
CUDA plan, so the two backends stay structurally comparable, and it traces trivially.

Nothing here is model-specific: it reads `model.ir.json` + `tensors.bin` and works for
whatever the frontend lowered.
"""
import json
import os

import numpy as np
import torch


def load_ir_package(path):
    """Read an IR package directory into (ir, {tensor_id: ndarray})."""
    with open(os.path.join(path, "model.ir.json")) as f:
        ir = json.load(f)
    blob = np.fromfile(os.path.join(path, "tensors.bin"), dtype=np.uint8)
    dtypes = {"float64": "<f8", "float32": "<f4", "int32": "<i4", "int64": "<i8",
              "bool": "u1"}
    T = {}
    for rec in ir["tensors"]:
        dt = np.dtype(dtypes[rec["dtype"]])
        n = int(np.prod(rec["shape"])) if rec["shape"] else 1
        a = blob[rec["offset"]:rec["offset"] + rec["nbytes"]].view(dt)[:n]
        T[rec["id"]] = a.reshape(rec["shape"]).copy()
    return ir, T


def _sym_shape(shape, symvals):
    """Resolve a serialised shape -- ints or {'$sym': expr} -- to concrete ints.

    Same restricted-eval contract as `schema.bind_shape`: the expressions come from our
    own shape algebra, never from the model file.

    Nothing here may raise.  The previous version tried `int(e)` and caught the
    ValueError, which is fine in eager but not under torch.export: Dynamo constant-folds
    the call, the exception escapes the fold, and an export dies with

        constant fold exception: invalid literal for int() with base 10: 'nt0'

    A bare symbol name (all this IR contains) is a lookup in `symvals`; a plain integer
    needs no eval; only a compound expression falls through to it.
    """
    out = []
    for d in shape:
        if isinstance(d, dict) and "$sym" in d:
            s = str(d["$sym"]).strip()
            if s in symvals:
                out.append(int(symvals[s]))
            elif s.lstrip("+-").isdigit():
                out.append(int(s))
            else:
                out.append(int(eval(s, {"__builtins__": {}}, dict(symvals))))
        else:
            out.append(int(d))
    return out


class TorchEnergyDAG(torch.nn.Module):
    """The energy DAG of a compressed model, as a torch module.

    `forward(D)` returns the total energy; `grad(D)` returns dE/dD.  Both are plain
    tensor programs with no autograd, no data-dependent control flow and no host
    synchronisation, which is what lets the pair be captured into a CUDA graph and
    traced into a TorchScript artifact.

    Atom types are a *build-time* argument: the type vector does not change during a
    run, so the gather offsets are resolved once and the module is specialised to that
    ordering.  A different ordering is a different module -- the same contract the CUDA
    plan has, and the reason both sides check `atypes.bin`.
    """

    def __init__(self, ir, tensors, atypes, device="cuda", dtype=torch.float64):
        super().__init__()
        self.ir = ir
        self.device = torch.device(device)
        self.dtype = dtype
        self.ntypes = int(ir["model"]["ntypes"])
        atypes = np.asarray(atypes, np.int64).reshape(-1)
        self.natoms = int(atypes.size)
        self._atypes_np = atypes
        self._type_rows = None
        self._valid = None
        self.sym = {"n": self.natoms}
        for t in range(self.ntypes):
            self.sym["nt%d" % t] = int((atypes == t).sum())

        # every tensor the IR names, as a device tensor.  Kept in a plain dict rather
        # than register_buffer: the ids are integers and there can be thousands of them,
        # and nothing here needs state_dict serialisation.
        self.t = {}
        for rec in ir["tensors"]:
            arr = tensors[rec["id"]]
            if rec["dtype"] == "float64":
                self.t[rec["id"]] = torch.as_tensor(
                    np.ascontiguousarray(arr), dtype=dtype, device=self.device)
            else:
                self.t[rec["id"]] = torch.as_tensor(
                    np.ascontiguousarray(arr), device=self.device)

        # per-type row selection.  When the atoms arrive grouped by type -- what every
        # real caller feeds, and what export_plan.py guarantees -- the selection is one
        # contiguous run, so `narrow` replaces the gather with a view: no kernel, no
        # copy.  This is the torch-side twin of the planner's
        # `_elide_contiguous_gathers`.
        self.gather = {}
        for t in range(self.ntypes):
            rows = np.nonzero(atypes == t)[0]
            if rows.size and rows[-1] - rows[0] + 1 == rows.size:
                self.gather[t] = ("run", int(rows[0]), int(rows.size))
            else:
                self.gather[t] = ("idx", torch.as_tensor(rows, dtype=torch.long,
                                                         device=self.device))

        self.outputs = ir["dag"]["outputs"]
        self.nodes = ir["dag"]["nodes"]
        self.by_id = {n["id"]: n for n in self.nodes}
        self._plan_scatter()

        # Materialise these two now rather than on first use.  torch.export refuses to
        # trace a module that mutates its own attributes, and the lazy properties below
        # did exactly that -- on the first forward, which during an export is inside the
        # trace.  The failure is "Mutating module attribute _type_rows during export",
        # and it is dtype-independent: an fp64 export only escaped it by having been
        # warmed up first.
        self._valid = (atypes >= 0).astype(np.float64)
        self._type_rows = torch.as_tensor(atypes, dtype=torch.long, device=self.device)

    def _plan_scatter(self):
        """Decide, per node, how its cotangent is accumulated.

        The descriptor's cotangent is the largest tensor in the backward and every
        element of it is written exactly once -- the per-type blocks tile it.  Allocating
        it zero-filled and adding two blocks into it is three passes over 33 MB of
        nothing.  When the consumers of a node are contiguous gathers that tile it, the
        VJP writes each block straight in instead.

        `tile[node]` is None when the node needs the general zero-and-add path.
        """
        consumers = {}
        for n in self.nodes:
            for i in n.get("inputs", []):
                consumers.setdefault(i, []).append(n)

        self.tile = {}
        for n in self.nodes:
            if n["op"] not in ("Input", "Reshape", "Transpose", "Add", "Mul", "Tanh",
                               "Sigmoid", "SiLU", "ScaleShift", "Bias", "Concat",
                               "Slice", "MaskByValidType", "GatherByType"):
                continue
            cs = consumers.get(n["id"], [])
            if not cs or any(c["op"] != "GatherByType" for c in cs):
                continue
            runs = []
            ok = True
            for c in cs:
                g = self.gather[int(c["attrs"]["type"])]
                if g[0] != "run":
                    ok = False
                    break
                runs.append((c["id"], g[1], g[2]))
            if not ok:
                continue
            runs.sort(key=lambda r: r[1])
            end = 0
            for _, off, cnt in runs:
                if off != end:
                    ok = False
                    break
                end = off + cnt
            if ok:
                self.tile[n["id"]] = runs

        # A Linear fed by a contiguous gather over a tiled parent can have its gradient
        # GEMM aimed straight at the parent's slice.  Without this the VJP would form the
        # block in a fresh tensor and then copy it in -- 33 MB of pure movement, and the
        # single largest regression the explicit VJP had against autograd's fused path.
        self.direct = {}
        self.direct_gathers = set()
        for n in self.nodes:
            if n["op"] != "Linear":
                continue
            src = self.by_id.get(n["inputs"][0])
            if src is None or src["op"] != "GatherByType":
                continue
            if n["attrs"].get("transpose_w") or n["attrs"].get("transpose_x"):
                continue
            parent = src["inputs"][0]
            if parent not in self.tile:
                continue
            kind = self.gather[int(src["attrs"]["type"])]
            if kind[0] != "run":
                continue
            self.direct[n["id"]] = (parent, kind[1], kind[2])
            # the gather's own cotangent is consumed here, never materialised
            self.direct_gathers.add(src["id"])

    # -- forward --------------------------------------------------------------
    def _gather_by_type(self, x, t):
        kind = self.gather[t][0]
        if kind == "run":
            _, off, n = self.gather[t]
            return x.narrow(0, off, n)
        return x.index_select(0, self.gather[t][1])

    def _fwd_op(self, n, v):
        op = n["op"]
        ins = [v[i] for i in n.get("inputs", [])]
        a = n.get("attrs", {})

        if op == "Input":
            return v["__input__"][a["name"]]
        if op == "Const":
            return self.t[a["tensor"]]
        if op == "Linear":
            w = self.t[a["tensor"]]
            if a.get("transpose_w"):
                w = w.t()
            # transpose_x is never set by our frontend; assert rather than silently
            # computing the wrong product.
            assert not a.get("transpose_x"), "transpose_x is not implemented"
            return torch.matmul(ins[0], w)
        if op == "Bias":
            return ins[0] + self.t[a["tensor"]]
        if op == "Tanh":
            return torch.tanh(ins[0])
        if op == "Sigmoid":
            return torch.sigmoid(ins[0])
        if op == "SiLU":
            x = ins[0]
            return x * torch.sigmoid(x)
        if op == "Add":
            return ins[0] + ins[1]
        if op == "Mul":
            return ins[0] * ins[1]
        if op == "Sub":
            return ins[0] - ins[1]
        if op == "Div":
            return ins[0] / ins[1]
        if op == "ScaleShift":
            # scale/shift are indexed by atom type, so they arrive as (n,) while the
            # operand is (n, 1).  Multiplying those two directly broadcasts along the
            # *last* axis and silently yields an (n, n) tensor -- the per-atom vector has
            # to be given a trailing axis first.
            sc = self.t[a["scale"]] if a.get("scale") is not None else None
            sh = self.t[a["shift"]] if a.get("shift") is not None else None
            x = ins[0]
            if sc is not None:
                x = x * self._per_atom(sc, x.dim())
            if sh is not None:
                x = x + self._per_atom(sh, x.dim())
            return x
        if op == "Concat":
            return torch.cat(ins, dim=int(a.get("axis", 0)))
        if op == "Slice":
            ax = int(a.get("axis", 0))
            lo, hi = int(a["start"]), int(a["end"])
            return ins[0].narrow(ax, lo, hi - lo)
        if op == "Reshape":
            return ins[0].reshape(_sym_shape(a["shape"], self.sym))
        if op == "Transpose":
            return ins[0].transpose(int(a["dim0"]), int(a["dim1"]))
        if op == "GatherByType":
            return self._gather_by_type(ins[0], int(a["type"]))
        if op == "MaskByValidType":
            return ins[0] * self._valid_mask(ins[0].dim())
        if op == "SumAtomicEnergy":
            return ins[0].reshape(-1).sum()
        raise NotImplementedError("torch backend: op %s is not implemented" % op)

    def _forward_values(self, D):
        v = {"__input__": {"descriptor": D, "type": self.type_rows}}
        for n in self.nodes:
            v[n["id"]] = self._fwd_op(n, v)
        return v

    def forward(self, D):
        """Returns (energy, per-atom energy).  No autograd graph is built."""
        with torch.no_grad():
            v = self._forward_values(D)
            self._v = v
            return v[self.outputs["energy"]], v[self.outputs["atom_energy"]].reshape(-1)

    # -- backward (explicit VJP) ----------------------------------------------
    @staticmethod
    def _acc(g, nid, x):
        if nid in g:
            g[nid] = g[nid] + x
        else:
            g[nid] = x

    def forward_grad(self, D):
        """(energy, per-atom energy, dE/dD) in one pass.

        One forward, then a reverse walk over the same node list the CUDA planner walks.
        The seed is one per atom because E is the sum of the per-atom energies.
        """
        with torch.no_grad():
            v = self._forward_values(D)
            # The seed goes on the *energy* node, not on `atom_energy`: in this IR
            # `atom_energy` names the concatenated per-atom vector, and it is the sum
            # node downstream of it that the scalar comes from.  Seeding atom_energy
            # with a scalar is the mistake that makes the first Concat's VJP try to
            # narrow a 0-dim tensor.
            g = {self.outputs["energy"]: torch.ones_like(v[self.outputs["energy"]])}

            # Nodes whose cotangent is written exactly once, in contiguous blocks, by
            # their gathers: allocate `empty` and let each gather write its own slice,
            # rather than zero-filling and adding.
            for nid in self.tile:
                g[nid] = torch.empty_like(v[nid])
            tiled_consumer = {cid for runs in self.tile.values()
                              for cid, _, _ in runs}

            for n in reversed(self.nodes):
                gn = g.get(n["id"])
                if gn is None:
                    continue
                op = n["op"]
                ins = n.get("inputs", [])
                a = n.get("attrs", {})
                if op in ("Const", "Input"):
                    continue
                if op == "SumAtomicEnergy":
                    self._acc(g, ins[0], gn.expand(v[ins[0]].shape))
                elif op == "Linear":
                    w = self.t[a["tensor"]]
                    if a.get("transpose_w"):
                        w = w.t()
                    d = self.direct.get(n["id"])
                    if d is not None:
                        parent, off, cnt = d
                        torch.matmul(gn, w.t(), out=g[parent].narrow(0, off, cnt))
                    else:
                        self._acc(g, ins[0], torch.matmul(gn, w.t()))
                elif op == "Bias":
                    self._acc(g, ins[0], gn)
                elif op == "MaskByValidType":
                    self._acc(g, ins[0], gn * self._valid_mask(gn.dim()))
                elif op == "Tanh":
                    y = v[n["id"]]
                    self._acc(g, ins[0], gn * (1.0 - y * y))
                elif op == "Sigmoid":
                    y = v[n["id"]]
                    self._acc(g, ins[0], gn * y * (1.0 - y))
                elif op == "SiLU":
                    s = torch.sigmoid(v[ins[0]])
                    self._acc(g, ins[0], gn * (s + v[n["id"]] * (1.0 - s)))
                elif op == "Add":
                    self._acc(g, ins[0], gn)
                    self._acc(g, ins[1], gn)
                elif op == "Sub":
                    self._acc(g, ins[0], gn)
                    self._acc(g, ins[1], -gn)
                elif op == "Mul":
                    self._acc(g, ins[0], gn * v[ins[1]])
                    self._acc(g, ins[1], gn * v[ins[0]])
                elif op == "Div":
                    self._acc(g, ins[0], gn / v[ins[1]])
                    self._acc(g, ins[1], -gn * v[ins[0]] / (v[ins[1]] * v[ins[1]]))
                elif op == "ScaleShift":
                    sc = self.t[a["scale"]] if a.get("scale") is not None else None
                    self._acc(g, ins[0],
                              gn * self._per_atom(sc, gn.dim()) if sc is not None
                              else gn)
                elif op == "Reshape":
                    self._acc(g, ins[0], gn.reshape(v[ins[0]].shape))
                elif op == "Transpose":
                    self._acc(g, ins[0],
                              gn.transpose(int(a["dim0"]), int(a["dim1"])))
                elif op == "Concat":
                    off = 0
                    for src in ins:
                        cnt = v[src].shape[0]
                        self._acc(g, src, gn.narrow(0, off, cnt))
                        off += cnt
                elif op == "Slice":
                    ax = int(a.get("axis", 0))
                    lo, hi = int(a["start"]), int(a["end"])
                    # a sliced node is never a tiled parent, but assert the assumption
                    # rather than silently adding into an uninitialised buffer
                    assert ins[0] not in self.tile, "Slice into a tiled parent"
                    if ins[0] not in g:
                        g[ins[0]] = torch.zeros_like(v[ins[0]])
                    g[ins[0]].narrow(ax, lo, hi - lo).add_(gn)
                elif op == "GatherByType":
                    if n["id"] in self.direct_gathers:
                        continue            # its Linear wrote the gradient already
                    src = ins[0]
                    kind = self.gather[int(a["type"])]
                    if kind[0] != "run":
                        if src not in g:
                            g[src] = torch.zeros_like(v[src])
                        g[src].index_add_(0, kind[1], gn)
                    else:
                        _, off, cnt = kind
                        if n["id"] in tiled_consumer:
                            # the parent was allocated empty for exactly this write
                            g[src].narrow(0, off, cnt).copy_(gn)
                        else:
                            if src not in g:
                                g[src] = torch.zeros_like(v[src])
                            g[src].narrow(0, off, cnt).add_(gn)
                else:
                    raise NotImplementedError("torch backend: no VJP for %s" % op)
            return (v[self.outputs["energy"]],
                    v[self.outputs["atom_energy"]].reshape(-1),
                    g[self.ir["dag"]["inputs"]["descriptor"]])

    def _per_atom(self, table, ndim):
        """`table[type]` shaped so it broadcasts along the feature axis, not across atoms."""
        v = table[self.type_rows]
        return v.reshape(-1, *([1] * (ndim - 1)))

    def _valid_mask(self, ndim):
        """1.0 where the atom has a real type, 0.0 on padding.

        `MaskByValidType` is the padding mask, not a per-type selector: it keys off
        `type >= 0`, matching the CUDA backend's `k_mask`.  Reading it as
        `type == attrs["type"]` fails outright, because the op carries no `type` attr --
        the type vector is a model *input* here.
        """
        if self._valid is None:
            self._valid = (self._atypes_np >= 0).astype(np.float64)
        m = torch.as_tensor(self._valid, dtype=self.dtype, device=self.device)
        return m.reshape(-1, *([1] * (ndim - 1)))

    @property
    def type_rows(self):
        """The per-atom type vector as a device tensor, built once.

        ScaleShift and MaskByValidType index it; the gather does not, because it was
        resolved to a slice or an index tensor at build time.
        """
        if self._type_rows is None:
            self._type_rows = torch.as_tensor(
                self._atypes_np, dtype=torch.long, device=self.device)
        return self._type_rows
