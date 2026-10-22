#!/usr/bin/env python
"""G2: import the v1.4 `model.cbin` into an IR v2 package and verify it.

  python tools/g2_import_cbin.py

Three results are required (指导_v3 §8 G2):
  1. the package is versioned and passes validate()/check_resources();
  2. the numbers match the frozen graph reference exactly;
  3. the IR built from the cbin is *structurally identical* to the IR built from
     the GraphDef -- i.e. the v1.4 model, once through the IR, still describes the
     same computation (so the planner will pick the same fast path).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ir.cbin_importer import import_cbin            # noqa: E402
from ir.schema import check_compatibility, load_package, save_package  # noqa: E402
from tools.verify_common import verify              # noqa: E402

from ir.paths import ROOT, V14             # noqa: E402
MANIFEST = os.path.join(V14, "export", "manifest.json")
CBIN = os.path.join(V14, "export", "model.cbin")
GRAPH = os.path.join(V14, "input", "graph-compress.pb")
REF = os.path.join(ROOT, "results", "g0", "reference_v1_water_compress.npz")
OUT = os.path.join(ROOT, "results", "g2", "v1_from_cbin.dpce")
OUT_GRAPH = os.path.join(ROOT, "results", "g1", "v1.dpce")


def signature(ir):
    """Structural fingerprint: op sequence + input wiring, ignoring tensor ids."""
    nodes = ir["dag"]["nodes"]
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    sig = []
    for n in nodes:
        a = {k: v for k, v in n["attrs"].items() if k != "tensor"}
        shape = None
        if "tensor" in n["attrs"]:
            shape = tuple(ir["tensors"][n["attrs"]["tensor"]]["shape"])
        sig.append((n["op"], tuple(idx[i] for i in n["inputs"]),
                    json.dumps(a, sort_keys=True, default=str), shape))
    geo = {k: ir["geometry"][k] for k in
           ("cutoff", "cutoff_smoothing", "type_count", "sel", "n_slots",
            "n_dim", "n_channels", "axis_neuron", "descriptor_dim")}
    return sig, json.dumps(geo, sort_keys=True), ir["embedding"]["kind"], \
        sorted([(t["center_type"], t["neighbor_type"], t["n_segments"],
                 tuple(t["table_info"])) for t in ir["embedding"].get("tables", [])],
               key=repr)


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    print("=== G2: model.cbin -> IR v2 ===")
    ir, store, src, ver = import_cbin(MANIFEST, CBIN)
    print("  cbin %d bytes parsed in full; %d IR nodes, %d tensors"
          % (ver["cbin_bytes"], len(ir["dag"]["nodes"]), len(ir["tensors"])))
    print("  compatibility: %s" % json.dumps(check_compatibility(ir)))
    print("  resources   : %s" % json.dumps(ver["resources"]))
    save_package(ir, store, src, ver, OUT)
    print("  -> %s" % OUT)

    r = verify(OUT, GRAPH, REF, label="v1 IR from model.cbin")
    print("  => %d checks, %d failed" % (r["checks"], r["failed"]))

    print("\n=== structural identity with the GraphDef-built IR ===")
    if not os.path.exists(OUT_GRAPH):
        print("  [SKIP] %s missing -- run tools/g1_build_ir.py v1" % OUT_GRAPH)
        return 0 if r["failed"] == 0 else 1
    ir_g, _, _ = load_package(OUT_GRAPH)
    a, b = signature(ir), signature(ir_g)
    same = a == b
    print("  geometry identical : %s" % (a[1] == b[1]))
    print("  embedding identical: %s" % (a[2] == b[2] and a[3] == b[3]))
    print("  DAG identical      : %s (%d vs %d nodes)"
          % (a[0] == b[0], len(a[0]), len(b[0])))
    if not same:
        for i, (x, y) in enumerate(zip(a[0], b[0])):
            if x != y:
                print("    first difference at node %d:\n      cbin  %s\n      graph %s"
                      % (i, x, y))
                break
        if len(a[0]) != len(b[0]):
            print("    node count differs")
    print("  => structural identity: %s" % ("PASS" if same else "**FAIL**"))

    with open(os.path.join(ROOT, "results", "g2", "g2_report.json"), "w") as f:
        json.dump({"import": ver, "verify": r, "structural_identical": bool(same),
                   "nodes_cbin": len(a[0]), "nodes_graph": len(b[0])}, f, indent=1)
    return 0 if (r["failed"] == 0 and same) else 1


if __name__ == "__main__":
    sys.exit(main())
