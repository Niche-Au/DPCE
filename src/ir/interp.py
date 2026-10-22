#!/usr/bin/env python
"""CPU reference interpreter for DPCE Model IR v2: forward and analytic VJP.

This is the *oracle* backend of 指导_v3 §4.1 -- same IR, same semantics, executed on
the host in float64.  It is the reference the generic CUDA backend and the v1.4 fast
path are checked against, and the diagnostic for unsupported models.

Only gradients with respect to the model inputs are produced (no weight gradients),
as specified in 指导_v3 §3.4.

`OpEval` holds the per-op forward/VJP rules; `Interp` runs the model's energy DAG and
`SubDAG` runs a nested sub-graph (the uncompressed `MLPEmbedding`).
"""
import numpy as np

from .schema import IRError


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _align(m, x):
    """Broadcast a 1-D per-atom vector against a tensor whose leading axis is atoms."""
    m = np.asarray(m)
    x = np.asarray(x)
    if x.ndim == 0:
        return m
    if m.ndim == 1 and x.ndim > 1:
        return m.reshape((-1,) + (1,) * (x.ndim - 1))
    return m


def _unbroadcast(g, shape):
    """Sum a cotangent back down to `shape` (numpy broadcasting adjoint)."""
    g = np.asarray(g)
    shape = tuple(shape)
    if g.shape == shape:
        return g
    extra = g.ndim - len(shape)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, (gs, ss) in enumerate(zip(g.shape, shape))
                 if ss == 1 and gs != 1)
    if axes:
        g = g.sum(axis=axes, keepdims=True)
    return np.reshape(g, shape)


class OpEval:
    """Per-op forward and VJP rules, shared by the model DAG and nested sub-DAGs."""

    def __init__(self, tensors):
        self.T = tensors

    def _t(self, tid):
        return self.T[tid]

    def fwd(self, n, v, atype):
        op = n["op"]
        a = n["attrs"]
        ins = [v[i] for i in n["inputs"]]
        if op == "Const":
            return self._t(a["tensor"])
        if op == "GatherByType":
            return ins[0][atype == a["type"]]
        if op == "Linear":
            W = self._t(a["tensor"])
            if a.get("transpose_w"):
                W = W.T
            x = ins[0]
            if a.get("transpose_x"):
                x = np.swapaxes(x, -1, -2)
            return x @ W
        if op == "Bias":
            return ins[0] + self._t(a["tensor"])
        if op == "Tanh":
            return np.tanh(ins[0])
        if op == "Sigmoid":
            return _sigmoid(ins[0])
        if op == "SiLU":
            return ins[0] * _sigmoid(ins[0])
        if op == "Add":
            return ins[0] + ins[1]
        if op == "Mul":
            return ins[0] * ins[1]
        if op == "Sub":
            return ins[0] - ins[1]
        if op == "Div":
            return ins[0] / ins[1]
        if op == "ScaleShift":
            y = ins[0]
            if a.get("scale") is not None:
                y = y * _align(self._t(a["scale"])[atype], y)
            if a.get("shift") is not None:
                y = y + _align(self._t(a["shift"])[atype], y)
            return y
        if op == "Concat":
            return np.concatenate(ins, axis=a["axis"])
        if op == "Reshape":
            return np.reshape(ins[0], tuple(self._shape(a["shape"], atype)))
        if op == "Transpose":
            return np.transpose(ins[0], tuple(a["perm"]))
        if op == "MaskByValidType":
            m = (atype >= 0).astype(ins[0].dtype)
            return ins[0] * _align(m, ins[0])
        if op == "SumAtomicEnergy":
            return np.sum(ins[0])
        raise IRError("interpreter: op %s not implemented" % op)

    def bwd(self, n, v, atype, g, acc):
        """Reverse-mode step for one node; `acc(input_id, cotangent)` accumulates."""
        op = n["op"]
        a = n["attrs"]
        ins = [v[i] for i in n["inputs"]]
        if op in ("Input", "Const"):
            return
        if op == "GatherByType":
            out = np.zeros_like(ins[0])
            out[atype == a["type"]] += g
            acc(n["inputs"][0], out)
            return
        if op == "Linear":
            W = self._t(a["tensor"])
            if a.get("transpose_w"):
                W = W.T
            if a.get("transpose_x"):
                acc(n["inputs"][0], np.swapaxes(g @ W.T, -1, -2))
            else:
                acc(n["inputs"][0], g @ W.T)
            return
        if op == "Bias":
            acc(n["inputs"][0], g)
            return
        if op == "Tanh":
            # the derivative is in terms of the *output*, v[node], not the input
            y = v[n["id"]]
            acc(n["inputs"][0], g * (1.0 - y ** 2))
            return
        if op == "Sigmoid":
            y = v[n["id"]]
            acc(n["inputs"][0], g * y * (1.0 - y))
            return
        if op == "SiLU":
            x = ins[0]
            s = _sigmoid(x)
            acc(n["inputs"][0], g * (s + x * s * (1.0 - s)))
            return
        if op == "Add":
            acc(n["inputs"][0], _unbroadcast(g, np.shape(ins[0])))
            acc(n["inputs"][1], _unbroadcast(g, np.shape(ins[1])))
            return
        if op == "Sub":
            acc(n["inputs"][0], _unbroadcast(g, np.shape(ins[0])))
            acc(n["inputs"][1], _unbroadcast(-g, np.shape(ins[1])))
            return
        if op == "Mul":
            acc(n["inputs"][0], _unbroadcast(g * ins[1], np.shape(ins[0])))
            acc(n["inputs"][1], _unbroadcast(g * ins[0], np.shape(ins[1])))
            return
        if op == "Div":
            acc(n["inputs"][0], _unbroadcast(g / ins[1], np.shape(ins[0])))
            acc(n["inputs"][1], _unbroadcast(-g * ins[0] / ins[1] ** 2,
                                             np.shape(ins[1])))
            return
        if op == "ScaleShift":
            if a.get("scale") is not None:
                g = g * _align(self._t(a["scale"])[atype], g)
            acc(n["inputs"][0], g)
            return
        if op == "Concat":
            ax = a["axis"]
            sizes = [np.shape(x)[ax] for x in ins]
            cut = np.cumsum(sizes)[:-1]
            for i, part in enumerate(np.split(g, cut, axis=ax)):
                acc(n["inputs"][i], part)
            return
        if op == "Reshape":
            acc(n["inputs"][0], np.reshape(g, np.shape(ins[0])))
            return
        if op == "Transpose":
            acc(n["inputs"][0], np.transpose(g, np.argsort(a["perm"])))
            return
        if op == "MaskByValidType":
            m = (atype >= 0).astype(g.dtype)
            acc(n["inputs"][0], g * _align(m, g))
            return
        if op == "SumAtomicEnergy":
            acc(n["inputs"][0], np.broadcast_to(g, np.shape(ins[0])).copy())
            return
        raise IRError("interpreter VJP: op %s not implemented" % op)

    def _shape(self, shape, atype):
        from .schema import bind_shape
        sym = {"n": int(np.shape(atype)[0]), "nall": int(np.shape(atype)[0]), "nf": 1}
        for t in range(16):
            sym["nt%d" % t] = int((np.asarray(atype) == t).sum())
        return bind_shape(shape, sym)


class Interp(OpEval):
    def __init__(self, ir, tensors):
        super().__init__(tensors)
        self.ir = ir
        self.nodes = {n["id"]: n for n in ir["dag"]["nodes"]}
        self.ntypes = ir["model"]["ntypes"]
        self.sel = list(ir["geometry"]["sel"])
        self.n_slots = int(ir["geometry"]["n_slots"])
        self.n_dim = int(ir["geometry"]["n_dim"])
        self.M = int(ir["geometry"]["n_channels"])
        self.axis = int(ir["geometry"]["axis_neuron"])
        self.divisor = float(ir["geometry"]["normalization"]["divisor"])

    def forward(self, descriptor, atype, override=None):
        """descriptor [n, D]; atype [n] int -> dict of IR node id -> value.

        `override` pins the value of individual nodes -- used by the node-level
        finite-difference check that validates each VJP rule in isolation.
        """
        override = override or {}
        ctx = {}
        for name, nid in self.ir["dag"]["inputs"].items():
            if name == "descriptor":
                ctx[nid] = np.asarray(descriptor, dtype=np.float64)
            elif name == "type":
                ctx[nid] = np.asarray(atype, dtype=np.int64)
            else:
                raise IRError("interpreter: unknown model input %r" % name)
        v = {}
        for n in self.ir["dag"]["nodes"]:
            nid = n["id"]
            if nid in override:
                v[nid] = override[nid]
            elif nid in ctx:
                v[nid] = ctx[nid]
            else:
                v[nid] = self.fwd(n, v, atype)
        return v

    def vjp(self, v, atype, seed_nid):
        """Reverse-mode over the DAG.  Returns {node_id: cotangent}."""
        bar = {nid: None for nid in self.nodes}
        bar[seed_nid] = np.array(1.0)

        def acc(nid, g):
            if g is None:
                return
            if bar.get(nid) is None:
                bar[nid] = np.array(g, dtype=np.float64)
            else:
                bar[nid] = bar[nid] + g

        order = [n["id"] for n in self.ir["dag"]["nodes"]]
        for nid in reversed(order):
            g = bar.get(nid)
            if g is None:
                continue
            self.bwd(self.nodes[nid], v, atype, g, acc)
        return bar

    def eval(self, descriptor, atype):
        v = self.forward(descriptor, atype)
        out = self.ir["dag"]["outputs"]
        g = self.vjp(v, atype, out["energy"])
        desc_nid = self.ir["dag"]["inputs"]["descriptor"]
        return {"atom_energy": np.asarray(v[out["atom_energy"]]).reshape(-1),
                "energy": float(np.asarray(v[out["energy"]]).ravel()[0]),
                "dE_ddescriptor": np.asarray(g[desc_nid])}


class SubDAG(OpEval):
    """A nested IR sub-graph, as carried by `MLPEmbedding`."""

    def __init__(self, sd, tensors):
        super().__init__(tensors)
        self.sd = sd
        self.nodes = {n["id"]: n for n in sd["nodes"]}
        self.order = [n["id"] for n in sd["nodes"]]
        self.inputs = sd["inputs"]
        self.outputs = sd["outputs"]

    def forward(self, feed):
        v = {}
        for nm, nid in self.inputs.items():
            v[nid] = np.asarray(feed[nm], dtype=np.float64)
        for nid in self.order:
            if nid in v:
                continue
            v[nid] = self.fwd(self.nodes[nid], v, None)
        return v

    def vjp(self, v, out_name="y", seed=None):
        """Gradient of a scalar objective w.r.t. the sub-DAG inputs.

        `seed` is the cotangent on the named output (defaults to all ones).
        """
        out_nid = self.outputs[out_name]
        bar = {nid: None for nid in self.nodes}
        if seed is None:
            bar[out_nid] = np.ones_like(v[out_nid], dtype=np.float64)
        else:
            bar[out_nid] = np.asarray(seed, dtype=np.float64)

        def acc(nid, g):
            if g is None:
                return
            if bar.get(nid) is None:
                bar[nid] = np.array(g, dtype=np.float64)
            else:
                bar[nid] = bar[nid] + g

        for nid in reversed(self.order):
            g = bar.get(nid)
            if g is None:
                continue
            self.bwd(self.nodes[nid], v, None, g, acc)
        return {nm: bar[nid] for nm, nid in self.inputs.items()}
