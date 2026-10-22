#!/usr/bin/env python
"""`SeAContract` -- the se_e2_a descriptor as one IR op, plus its analytic VJP.

Forward (matched structurally from the graph in `frontend._descriptor_chain`):

    A[n,c,k]   = sum_{nb} sum_s  R_nb[n,s,c] * G_nb[n,s,k]
    Abar       = A / n_slots
    C          = Abar[:, :, :axis]
    D          = Abar^T C            (batched, adj_x -- the graph's BatchMatMulV2)
    descriptor = reshape(D, [n, M*axis])

`G_nb` is the embedding for the (center type, neighbor type) pair:

  * `tabulated` -- `TabulateFusion*` lookup: `G[s,k] = poly(table, R[s,0])[k]`
  * `mlp`       -- the uncompressed edge-embedding sub-DAG: `G[s,:] = Embed(R[s,0])`

Backward, for a cotangent U = dE/dD:

    dAbar[n,c,j] = sum_{l<axis} U[n,j,l] Abar[n,c,l]
                 + [j<axis] * sum_k  U[n,k,j] Abar[n,c,k]
    dA           = dAbar / n_slots
    dR_nb[n,s,c] = sum_k dA[n,c,k] G_nb[n,s,k]
    dR_nb[n,s,0] += dG_nb[n,s]            (embedding VJP w.r.t. the distance)

This is the hand-off point of 指导_v3 §3.4: the IR compiler takes the gradient down
to the descriptor, and the descriptor's analytic VJP takes it from there to the
geometry.  The geometry half (R -> forces/virial) is in `geometry.py`.
"""
import numpy as np


class SeAContract:
    def __init__(self, ir, tensors):
        g = ir["geometry"]
        self.sel = list(g["sel"])
        self.ntypes = int(g["type_count"])
        self.n_slots = int(g["n_slots"])
        self.n_dim = int(g["n_dim"])
        self.M = int(g["n_channels"])
        self.axis = int(g["axis_neuron"])
        self.divisor = float(g["normalization"]["divisor"])
        self.kind = ir["embedding"]["kind"]
        self.tables = {}
        self.subdags = {}
        if self.kind == "tabulated":
            for t in ir["embedding"]["tables"]:
                self.tables[(t["center_type"], t["neighbor_type"])] = {
                    "coef": np.asarray(tensors[t["tensor"]]),
                    "info": list(t["table_info"]),
                    "M": int(t["channels"]),
                    "order": int(t["order"]),
                    "n_seg": int(t["n_segments"]),
                }
        else:
            from .interp import SubDAG
            for gr in ir["embedding"]["groups"]:
                self.subdags[(gr["center_type"], gr["neighbor_type"])] = \
                    SubDAG(gr["subdag"], tensors)

    # ------------------------------------------------------------- table
    @staticmethod
    def locate(xx, info, n_seg):
        """Replicates `locate_xx_se_a` (both ends clamped, t = 0 outside)."""
        lower, upper, mx, st0, st1 = (info[0], info[1], info[2], info[3], info[4])
        first = int((upper - lower) / st0)
        xx = np.asarray(xx, dtype=np.float64)
        idx = np.empty(xx.shape, dtype=np.int64)
        t = np.empty(xx.shape, dtype=np.float64)
        m0 = xx < lower
        m1 = (~m0) & (xx < upper)
        m2 = (~m0) & (~m1) & (xx < mx)
        m3 = ~(m0 | m1 | m2)
        idx[m0] = 0
        t[m0] = 0.0
        idx[m1] = ((xx[m1] - lower) / st0).astype(np.int64)
        t[m1] = xx[m1] - (idx[m1] * st0 + lower)
        idx[m2] = first + ((xx[m2] - upper) / st1).astype(np.int64)
        t[m2] = xx[m2] - ((idx[m2] - first) * st1 + upper)
        idx[m3] = n_seg - 1
        t[m3] = 0.0
        return idx, t

    def poly(self, tab, s):
        """s [N] -> [N, M]; 5th-order Horner in the local variable t."""
        idx, t = self.locate(s, tab["info"], tab["n_seg"])
        co = tab["coef"].reshape(-1, tab["M"], tab["order"] + 1)[idx]
        tt = t[:, None]
        return (co[..., 0] + tt * (co[..., 1] + tt * (co[..., 2] + tt * (
            co[..., 3] + tt * (co[..., 4] + tt * co[..., 5])))))

    def dpoly(self, tab, s):
        idx, t = self.locate(s, tab["info"], tab["n_seg"])
        co = tab["coef"].reshape(-1, tab["M"], tab["order"] + 1)[idx]
        tt = t[:, None]
        return (co[..., 1] + tt * (2.0 * co[..., 2] + tt * (3.0 * co[..., 3] + tt * (
            4.0 * co[..., 4] + tt * 5.0 * co[..., 5]))))

    # ----------------------------------------------------------- embedding
    def _embed(self, ct, nb, dist):
        """G for one group: dist [N] -> [N, M]."""
        if self.kind == "tabulated":
            return self.poly(self.tables[(ct, nb)], dist)
        sd = self.subdags[(ct, nb)]
        v = sd.forward({"x": dist.reshape(-1, 1)})
        return v[sd.outputs["y"]]

    def _embed_vjp(self, ct, nb, dist, dG):
        """Vector-Jacobian product of the embedding: dG [N, M] -> d(dist) [N]."""
        if self.kind == "tabulated":
            return (dG * self.dpoly(self.tables[(ct, nb)], dist)).sum(axis=1)
        sd = self.subdags[(ct, nb)]
        v = sd.forward({"x": dist.reshape(-1, 1)})
        return sd.vjp(v, "y", dG)["x"].reshape(-1)

    # ----------------------------------------------------------- forward
    def forward(self, R, atype):
        """R [n, n_slots, n_dim] (normalised) -> descriptor [n, M*axis]."""
        n = R.shape[0]
        D = np.zeros((n, self.M * self.axis), dtype=np.float64)
        for ct in range(self.ntypes):
            idx = np.where(atype == ct)[0]
            if not idx.size:
                continue
            Abar = self._abar(R[idx], ct)
            C = Abar[:, :, :self.axis]
            Dm = np.einsum("nck,ncl->nkl", Abar, C)
            D[idx] = Dm.reshape(idx.size, -1)
        return D

    def _blocks(self, Rc, ct):
        """[(off, s, blk, dist, G)] for every neighbor type of this center type."""
        out = []
        off = 0
        for nb, s in enumerate(self.sel):
            if s == 0:
                off += s
                continue
            blk = Rc[:, off:off + s, :]
            dist = blk[:, :, 0].reshape(-1)
            G = self._embed(ct, nb, dist).reshape(Rc.shape[0], s, self.M)
            out.append((off, s, blk, dist, G))
            off += s
        return out

    def _abar(self, Rc, ct):
        n = Rc.shape[0]
        A = np.zeros((n, self.n_dim, self.M), dtype=np.float64)
        for (off, s, blk, dist, G) in self._blocks(Rc, ct):
            A += np.einsum("nsc,nsk->nck", blk, G)
        return A / float(self.divisor)

    # --------------------------------------------------------------- VJP
    def vjp(self, U, R, atype):
        """U = dE/dD [n, M*axis] -> dE/dR [n, n_slots, n_dim]."""
        n = R.shape[0]
        dR = np.zeros_like(R)
        for ct in range(self.ntypes):
            idx = np.where(atype == ct)[0]
            if not idx.size:
                continue
            Rc = R[idx]
            Abar = self._abar(Rc, ct)
            Uc = U[idx].reshape(idx.size, self.M, self.axis)
            C = Abar[:, :, :self.axis]
            # term1: the explicit Abar in D = Abar^T C, over the contracted axis
            dAbar = np.einsum("njl,ncl->ncj", Uc[:, :, :self.axis], C)
            # term2: the Abar hidden inside C = Abar[:, :, :axis], only on the
            # first `axis` columns of the k index
            t2 = np.einsum("nkj,nck->ncj", Uc, Abar)
            dAbar[:, :, :self.axis] += t2
            dA = dAbar / float(self.divisor)
            g = np.zeros_like(Rc)
            for (off, s, blk, dist, G) in self._blocks(Rc, ct):
                g[:, off:off + s, :] = np.einsum("nck,nsk->nsc", dA, G)
                dG = np.einsum("nck,nsc->nsk", dA, blk).reshape(-1, self.M)
                g[:, off:off + s, 0] += self._embed_vjp(ct, nb_of(
                    self.sel, off), dist, dG).reshape(idx.size, s)
            dR[idx] = g
        return dR


def nb_of(sel, off):
    acc = 0
    for i, s in enumerate(sel):
        if acc == off:
            return i
        acc += int(s)
    return None
