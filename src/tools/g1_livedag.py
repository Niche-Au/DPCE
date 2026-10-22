#!/usr/bin/env python
"""G1 exploratory: fold the static (shape-plumbing) subgraph and print the live DAG
that remains between the descriptor output and o_atom_energy.

Read-only.  Output is the design input for the frontend matcher.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ir.graphdef import Graph, fold_static, make_symbols, const_array, sym_ok  # noqa: E402

import numpy as np  # noqa: E402

from ir.paths import GRAPHS                 # noqa: E402


def brief(v):
    if v is None:
        return "None"
    if isinstance(v, list):
        return "list[%d]" % len(v)
    a = np.asarray(v)
    if a.dtype == object:
        flat = a.ravel()
        vals = [x.e if hasattr(x, "e") else x for x in flat[:6]]
        if sym_ok(a):
            try:
                return "%s=%s" % (list(a.shape), [int(x) for x in flat[:6]])
            except Exception:
                return "%s=%s" % (list(a.shape), vals)
        return "%s=SYM%s" % (list(a.shape), vals)
    return "%s" % (list(a.shape),)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    g = Graph(GRAPHS[tag])
    sym = make_symbols(2, 138)
    val = fold_static(g, sym)
    print("# %s : %d nodes, %d statically folded" % (tag, len(g.node), len(val)))

    roots = ["o_atom_energy", "o_energy", "o_force", "o_virial", "o_descriptor"]
    sl, _ = g.backward(roots)
    # nodes whose value is the descriptor output region
    desc_roots = [n for n in ("o_descriptor",) if n in g.node]
    dsl, _ = g.backward(desc_roots)

    live = sorted(x for x in sl if x not in val and x not in dsl)
    print("# live non-descriptor nodes: %d" % len(live))
    print("# op histogram: %s" % dict(Counter(g.node[x].op for x in live).most_common()))

    # order by graph definition order
    order = [n for n in g.order if n in set(live)]
    cons = g.consumers(set(sl))
    for nm in order:
        n = g.node[nm]
        attrs = {k: v for k, v in n.attr.items()
                 if k in ("transpose_a", "transpose_b", "axis", "T", "dtype",
                          "begin_mask", "end_mask", "shrink_axis_mask",
                          "new_axis_mask", "keep_dims", "out_type", "index")}
        ins = []
        for i in n.inputs:
            if i in val:
                ins.append("%s=STATIC(%s)" % (i, brief(val[i])))
            elif i in g.node:
                ins.append(i)
            else:
                ins.append(i + "?")
        print("%-46s %-16s %s %s" % (nm, n.op, attrs, " <- " + ", ".join(ins)))
        print("%-46s   -> %s" % ("", cons.get(nm, [])))


if __name__ == "__main__":
    main()
