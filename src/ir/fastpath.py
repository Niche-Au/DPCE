#!/usr/bin/env python
"""Does this model fit the hand-written engine, or does it need the generic chain?

指导_v3 §8 G4: "planner 根据 shape 选择 v1.4 fast 或 generic".

The generic chain is correct for anything the frontend can lower, but it pays for that
generality: every fitting block becomes a handful of kernel launches and the
intermediate cotangents land in memory instead of staying in registers.  The v1.4 engine
is one fused kernel per direction and roughly 1.3x faster -- but it only understands one
model shape, hard-coded at compile time (see its own list: two elements, one table_info,
1500 segments, NSLOT=138 / LLS=100 / axis=16, a fixed 1600->240->240->240->1 Tanh stack,
a single type boundary).

So the planner asks this question and routes accordingly.  The point is not to prefer one
engine -- it is that a model the fast path cannot run must not be silently run by it, and
a model it can run should not pay the generic price.  Everything below is read off the IR,
so the decision is a property of the model rather than of a file name.

A model that fails any check is not "unsupported": it takes the generic path.  The reasons
are returned so the report can say which shape forced the choice.
"""
from .planner import IRError

# What src/runtime of the v1.4 engine was compiled for.  These are its compile-time
# constants, not tuning knobs -- changing one means recompiling that engine.
V14_NTYPES = 2
V14_N_SLOTS = 138
V14_N_CHANNELS = 100
V14_AXIS = 16
V14_N_DIM = 4
V14_N_SEGMENTS = 1500
V14_HIDDEN = [(1600, 240), (240, 240), (240, 240), (240, 1)]
V14_ACTIVATIONS = ["Tanh"]

BACKEND_FAST = "v1.4"
BACKEND_GENERIC = "generic"


def select_backend(ir):
    """-> (backend, reasons).  reasons is a list of strings, empty when the fast path fits."""
    r = []
    g = ir.get("geometry", {})
    m = ir.get("model", {})
    emb = ir.get("embedding", {})
    fit = ir.get("fitting", {})

    if m.get("family") != "se_e2_a":
        r.append("family is %s, the fast path is se_e2_a only" % m.get("family"))
    if emb.get("kind") != "tabulated":
        r.append("embedding is %s, the fast path is tabulated only" % emb.get("kind"))
    if int(m.get("ntypes", 0)) != V14_NTYPES:
        r.append("ntypes=%s, the fast path is compiled for %d"
                 % (m.get("ntypes"), V14_NTYPES))

    for name, got, want in (("n_slots", g.get("n_slots"), V14_N_SLOTS),
                            ("n_channels", g.get("n_channels"), V14_N_CHANNELS),
                            ("axis_neuron", g.get("axis_neuron"), V14_AXIS),
                            ("n_dim", g.get("n_dim"), V14_N_DIM)):
        if got is not None and int(got) != want:
            r.append("%s=%s, the fast path is compiled for %d" % (name, got, want))

    tabs = emb.get("tables") or []
    if tabs:
        # the fast path holds one table_info[6] and one segment count for every table;
        # per-table grids are exactly what the new compressed model introduced
        infos = {tuple(round(float(v), 12) for v in t["table_info"]) for t in tabs}
        segs = {int(t["n_segments"]) for t in tabs}
        if len(infos) != 1:
            r.append("the %d tables use %d different table_info grids; the fast path "
                     "holds one" % (len(tabs), len(infos)))
        if len(segs) != 1 or segs.pop() != V14_N_SEGMENTS:
            r.append("table segment counts are not all %d" % V14_N_SEGMENTS)

    acts = [a for a in (fit.get("activations") or [])]
    if acts != V14_ACTIVATIONS:
        r.append("activations %s; the fast path implements %s"
                 % (acts or "none", V14_ACTIVATIONS))
    # hidden_widths is the set of DISTINCT (in, out) pairs, not one entry per layer --
    # a 240->240 layer that repeats appears once.  Comparing it as a list rejects the
    # very model the fast path was written for.
    widths = {tuple(w) for w in (fit.get("hidden_widths") or [])}
    if widths != set(V14_HIDDEN):
        r.append("fitting widths %s; the fast path implements %s"
                 % (sorted(widths), V14_HIDDEN))
    # one fitting stack per center type
    want_layers = len(V14_HIDDEN) * V14_NTYPES
    if int(fit.get("linear_layers", 0)) != want_layers:
        r.append("%s linear layers; %d layers over %d types is %d"
                 % (fit.get("linear_layers"), len(V14_HIDDEN), V14_NTYPES, want_layers))

    return (BACKEND_GENERIC if r else BACKEND_FAST), r


def require_backend(ir, want):
    """Raise unless the planner would pick `want` -- for tests and for the report."""
    got, reasons = select_backend(ir)
    if got != want:
        raise IRError("backend is %s, expected %s: %s" % (got, want, "; ".join(reasons)))
    return got
