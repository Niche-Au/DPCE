#!/usr/bin/env python
"""Descriptor -> geometry VJP: dE/dR to forces and virial.

This is the half of the chain that `SeAContract.vjp` hands off to (指导_v3 §3.4).
It only needs the normalised r-matrix gradient plus the geometry the graph already
produced (`o_rij`, `o_nlist`) and the descriptor statistics (`t_std`, `t_avg`).

    a  = dE/dR[:,0]  / std[:,0]
    b_c = dE/dR[:,c] / std[:,c]
    q  = a f' u + g b + g' (b.d) u
         f = w/r,  f' = w'/r - w/r^2,  g = w/r^2,  g' = w'/r^2 - 2w/r^3
    F_i += q ; F_j -= q ; V_ab += -q_a d_b
"""
import numpy as np


def spline5_switch(r, rmin, rmax):
    w = np.ones_like(r)
    dw = np.zeros_like(r)
    mid = (r >= rmin) & (r < rmax)
    u = (r[mid] - rmin) / (rmax - rmin)
    du = 1.0 / (rmax - rmin)
    w[mid] = u ** 3 * (-6.0 * u ** 2 + 15.0 * u - 10.0) + 1.0
    dw[mid] = (3.0 * u ** 2 * (-6.0 * u ** 2 + 15.0 * u - 10.0)
               + u ** 3 * (-12.0 * u + 15.0)) * du
    w[r >= rmax] = 0.0
    dw[r >= rmax] = 0.0
    return w, dw


def force_virial(dE_dR, rij, nlist, t_std, n_slots, n_dim, rcut, rcut_smth,
                 atype):
    """dE/dR [n, n_slots, n_dim] -> (F [n,3], V [3,3])."""
    nloc = dE_dR.shape[0]
    rij = rij.reshape(nloc, n_slots, 3)
    nl = nlist.reshape(nloc, n_slots).astype(np.int64)
    real = nl >= 0

    r = np.linalg.norm(rij, axis=2)
    safe = np.where(r > 0, r, 1.0)
    u = rij / safe[:, :, None]
    w, dw = spline5_switch(r, rcut_smth, rcut)
    f = w / safe
    fp = dw / safe - w / safe ** 2
    g = w / safe ** 2
    gp = dw / safe ** 2 - 2.0 * w / safe ** 3

    std = t_std.reshape(-1, n_slots, n_dim)[atype]
    a = dE_dR[:, :, 0] / std[:, :, 0]
    bb = dE_dR[:, :, 1:n_dim] / std[:, :, 1:n_dim]

    bdotd = (bb * rij).sum(axis=2)
    q = (a[:, :, None] * fp[:, :, None] * u
         + g[:, :, None] * bb
         + gp[:, :, None] * bdotd[:, :, None] * u)
    q[~real] = 0.0

    F = np.zeros((nloc, 3), dtype=np.float64)
    np.add.at(F, np.repeat(np.arange(nloc), n_slots), q.reshape(-1, 3))
    tgt = nl.reshape(-1)
    ok = tgt >= 0
    np.add.at(F, tgt[ok], -q.reshape(-1, 3)[ok])
    V = -np.einsum("ea,eb->ab", q.reshape(-1, 3)[ok], rij.reshape(-1, 3)[ok])
    return F, V
