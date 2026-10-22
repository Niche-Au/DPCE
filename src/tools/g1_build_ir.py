#!/usr/bin/env python
"""G1: build the DPCE IR v2 package for one frozen graph.

  python tools/g1_build_ir.py <tag>

tag is the model's filename stem under models/.  Writes results/ir/<tag>.dpce/
and prints the proof trace: what the frontend found in the graph, and why it believes
the lowering is faithful.
"""
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.frontend import Frontend          # noqa: E402
from ir.schema import save_package, UnsupportedOp, _jdefault  # noqa: E402

from ir.paths import graph, package        # noqa: E402


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "newC"
    out = package(tag)
    try:
        fe = Frontend(graph(tag))
        ir, store, meta, chain = fe.build()
    except UnsupportedOp as e:
        print("UNSUPPORTED: %s" % e)
        traceback.print_exc()
        return 2
    except Exception as e:
        print("ERROR: %s" % e)
        traceback.print_exc()
        return 3

    save_package(ir, store, meta, {"proofs": meta["proofs"],
                                   "validation": meta["validation"]}, out)
    print("=== %s -> %s" % (tag, out))
    print("  type_map=%s ntypes=%d dtype=%s"
          % (ir["model"]["type_map"], ir["model"]["ntypes"],
             ir["model"]["dtype_policy"]))
    print("  geometry: rcut=%.3f smooth=%.3f sel=%s n_slots=%d axis=%d M=%d D=%d"
          % (ir["geometry"]["cutoff"], ir["geometry"]["cutoff_smoothing"],
             ir["geometry"]["sel"], ir["geometry"]["n_slots"],
             ir["geometry"]["axis_neuron"], ir["geometry"]["n_channels"],
             ir["geometry"]["descriptor_dim"]))
    print("  embedding kind: %s" % ir["embedding"]["kind"])
    for t in ir["embedding"].get("tables", []):
        print("    table (c=%d,n=%d) %6d seg x %d ch  table_info=%s"
              % (t["center_type"], t["neighbor_type"], t["n_segments"],
                 t["channels"], t["table_info"]))
    for g in ir["embedding"].get("groups", []):
        sd = g["subdag"]
        print("    mlp   (c=%d,n=%d) %d sub-DAG nodes, input=%r, ops=%s"
              % (g["center_type"], g["neighbor_type"], len(sd["nodes"]),
                 g["input"], sorted(set(n["op"] for n in sd["nodes"]))))
    print("  dag: %d nodes, %d tensors"
          % (len(ir["dag"]["nodes"]), len(ir["tensors"])))
    from collections import Counter
    print("  op counts: %s" % dict(Counter(n["op"] for n in ir["dag"]["nodes"])))
    print("  fitting: %s" % json.dumps(ir["fitting"], default=_jdefault))
    print("  validation proofs: %d" % len(meta["validation"]))
    for p in meta["validation"]:
        print("    - %s" % p)
    print("  matcher proofs: %d" % len(meta["proofs"]))
    for p in meta["proofs"]:
        d = p["detail"]
        d = {k: (v if not isinstance(v, list) or len(v) < 12 else v[:12] + ["..."])
             for k, v in d.items()} if isinstance(d, dict) else d
        print("    [%s] %s : %s" % (p["rule"], p["node"], json.dumps(d, default=_jdefault)[:300]))
    print("  --- DAG ---")
    for n in ir["dag"]["nodes"]:
        print("    %-5s %-20s %-28s %s"
              % (n["id"], n["op"], ",".join(n["inputs"]),
                 json.dumps(n["attrs"], default=_jdefault)[:110]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
